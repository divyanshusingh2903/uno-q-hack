"""
Per-class decision threshold tuning for a trained respiratory model.

Plain argmax on the softmax output is a big part of why Se stays low even
after rebalancing the train set (see RESULTS.md "What's still not fixed"):
the decision boundary itself never moves even though the class distribution
training saw did. This script replaces argmax(probs) with
argmax(probs * class_weight_vector) and searches the weight vector to
maximize ICBHI Score.

Weights are tuned on a validation split CARVED OUT OF TRAIN (never the test
set) to avoid leaking test-set information into the decision rule, then the
resulting weights are applied once to the untouched test set for the final
reported Score.

Usage:
    python train/tune_resp_thresholds.py --model models/stetho_resp_distilled_best.keras
    python train/tune_resp_thresholds.py --model models/stetho_model_best.keras --output_key respiratory
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESP_CLASSES = pp.RESP_CLASSES
DB_FLOOR = 80.0
VAL_FRACTION = 0.15
N_SEARCH_SAMPLES = 4000
SEED = 42


def normalize(x):
    return (x + DB_FLOOR) / DB_FLOOR


def load_split_arrays(split, original_only=False):
    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    meta = meta[meta.split == split]
    if original_only:
        # augment_respiratory.py appends synthetic copies that share
        # (source_file, cycle_index) with the real cycle they were derived
        # from, always at a higher `index` -- so the min-index row per group
        # is the real, unaugmented cycle. Threshold tuning needs to search
        # on the TEST-like natural class distribution (dominated by
        # "normal"), not the artificially rebalanced augmented-train
        # distribution (near 1:1:1:1) -- tuning against the wrong
        # distribution is why an earlier version of this script found
        # weights that scored 0.674 on its validation carve-out but only
        # 0.500 on the real test set.
        is_original = meta["index"] == meta.groupby(["source_file", "cycle_index"])["index"].transform("min")
        meta = meta[is_original]
    meta = meta.reset_index(drop=True)
    n = len(meta)
    X = np.empty((n, pp.N_MELS, pp.N_FRAMES, 1), dtype=np.float32)
    for i, p in enumerate(meta.filepath):
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
    y = meta.label_id.values.astype(np.int64)
    patient_id = meta.patient_id.values
    return X, y, patient_id


def carve_validation(X, y, patient_id, val_fraction=VAL_FRACTION, seed=SEED):
    """Patient-level split (never split a patient across tune-val /
    train-remainder) so threshold tuning doesn't see the same patients'
    cycles it's implicitly fit to. Caller must pass original_only=True
    arrays from load_split_arrays so this carve-out has the natural,
    test-like class distribution rather than the augmented one."""
    rng = np.random.RandomState(seed)
    patients = np.unique(patient_id)
    rng.shuffle(patients)
    n_val_patients = max(1, round(len(patients) * val_fraction))
    val_patients = set(patients[:n_val_patients])
    val_mask = np.array([p in val_patients for p in patient_id])
    return X[val_mask], y[val_mask], X[~val_mask], y[~val_mask]


def predict_probs(model, X, output_key=None, batch_size=128):
    probs = []
    for i in range(0, len(X), batch_size):
        out = model(X[i:i + batch_size], training=False)
        if output_key is not None:
            out = out[output_key]
        probs.append(out.numpy())
    return np.concatenate(probs, axis=0)


def score_from_preds(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(RESP_CLASSES)))
    normal_idx = RESP_CLASSES.index("normal")
    abnormal_idx = [RESP_CLASSES.index(c) for c in ("crackle", "wheeze", "both")]
    sp = cm[normal_idx, normal_idx] / max(cm[normal_idx].sum(), 1)
    tp_abnormal = sum(cm[i, i] for i in abnormal_idx)
    total_abnormal = sum(cm[i].sum() for i in abnormal_idx)
    se = tp_abnormal / max(total_abnormal, 1)
    return se, sp, (se + sp) / 2, cm


def search_weights(val_probs, val_y, n_samples=N_SEARCH_SAMPLES, seed=SEED):
    """Random search over per-class multiplicative weights (normal fixed at
    1.0; the other three searched relative to it) maximizing Score on the
    validation carve-out. Random search over 3 free dims is cheap and avoids
    grid-search's exponential blowup while still covering the space well."""
    rng = np.random.RandomState(seed)
    best_score, best_w = -1.0, np.ones(len(RESP_CLASSES))

    # log-uniform in [1/4, 4] per non-normal class
    log_range = np.log(4.0)
    candidates = np.exp(rng.uniform(-log_range, log_range, size=(n_samples, len(RESP_CLASSES) - 1)))
    for cand in candidates:
        w = np.concatenate([[1.0], cand])
        y_pred = np.argmax(val_probs * w[None, :], axis=1)
        _, _, score, _ = score_from_preds(val_y, y_pred)
        if score > best_score:
            best_score = score
            best_w = w
    return best_w, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="path to a .keras model")
    parser.add_argument("--output_key", default=None,
                         help="dict key for the respiratory output if the model returns a dict "
                              "(e.g. 'respiratory' for the shared multi-task model)")
    args = parser.parse_args()

    RUN_DIR = run_utils.start_run(REPO_ROOT / "logs", "tune_resp_thresholds")
    model = tf.keras.models.load_model(args.model)

    X_train, y_train, pid_train = load_split_arrays("train", original_only=True)
    X_val, y_val, _, _ = carve_validation(X_train, y_train, pid_train)
    X_test, y_test, _ = load_split_arrays("test")
    print(f"Validation carve-out (from train, patient-level): {len(y_val)} cycles")
    print(f"Test (untouched): {len(y_test)} cycles")

    val_probs = predict_probs(model, X_val, args.output_key)
    test_probs = predict_probs(model, X_test, args.output_key)

    # Baseline: plain argmax on test
    base_pred = np.argmax(test_probs, axis=1)
    base_se, base_sp, base_score, base_cm = score_from_preds(y_test, base_pred)
    print(f"\nBaseline (plain argmax) on test: Se={base_se:.3f} Sp={base_sp:.3f} Score={base_score:.3f}")

    best_w, val_score = search_weights(val_probs, y_val)
    print(f"\nTuned weights (normal fixed at 1.0): "
          + ", ".join(f"{c}={w:.3f}" for c, w in zip(RESP_CLASSES, best_w)))
    print(f"Validation Score with tuned weights: {val_score:.3f}")

    tuned_pred = np.argmax(test_probs * best_w[None, :], axis=1)
    tuned_se, tuned_sp, tuned_score, tuned_cm = score_from_preds(y_test, tuned_pred)
    print(f"\nTuned weights applied to held-out TEST: Se={tuned_se:.3f} Sp={tuned_sp:.3f} Score={tuned_score:.3f}")
    print(f"Confusion matrix (rows=true, cols=pred, order {RESP_CLASSES}):")
    print(tuned_cm)

    print(f"\nDelta vs plain argmax on test: Score {base_score:.3f} -> {tuned_score:.3f} "
          f"({'+' if tuned_score >= base_score else ''}{tuned_score - base_score:.3f})")

    out = {
        "model": args.model,
        "baseline": {"se": base_se, "sp": base_sp, "score": base_score, "confusion_matrix": base_cm.tolist()},
        "tuned_weights": dict(zip(RESP_CLASSES, best_w.tolist())),
        "tuned": {"se": tuned_se, "sp": tuned_sp, "score": tuned_score, "confusion_matrix": tuned_cm.tolist()},
    }
    out_path = RUN_DIR / "resp_threshold_tuning.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
