"""
Transfer-learning "teacher" for the respiratory task: frozen YAMNet
(AudioSet-pretrained, ~3.7M params -- far too big for the Uno Q, so this
model is never deployed) feeds a small trainable classifier head. The
premise, borrowed from how nearly every other small-data audio domain
(heart sound, cough/COVID, bioacoustics) gets its biggest single accuracy
jump: a backbone pretrained on ~2M AudioSet clips has already learned
general-purpose audio features that a from-scratch 65K-param CNN can't
discover from ~7.7K respiratory cycles alone.

This script:
  1. Computes (and caches) YAMNet embeddings for every respiratory cycle
     (requires train/extract_resp_waveforms.py to have been run first).
  2. Trains a small dense head on top of the frozen embeddings.
  3. Reports Se/Sp/Score on the test set, for direct comparison against
     the from-scratch baseline (Score=0.4915, see RESULTS.md).
  4. Saves the teacher's softmax probabilities on the TRAIN split to disk
     inside this run's logs/train_resp_teacher_yamnet_<id>/ folder --
     these are the soft targets distill_resp_student.py distills into the
     small on-device model (it auto-finds the latest such run folder).

Usage:
    python train/train_resp_teacher_yamnet.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, Model

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
WAV_DIR = PROCESSED_DIR / "respiratory_wav"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESP_CLASSES = pp.RESP_CLASSES
YAMNET_URL = "https://tfhub.dev/google/yamnet/1"
EMBED_DIM = 1024

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
FOCAL_GAMMA = 2.0


# ---------------------------------------------------------------------------
# YAMNet embeddings (frozen, cached to disk -- computed once, reused forever)
# ---------------------------------------------------------------------------
def compute_or_load_embeddings(yamnet, split, limit=None):
    cache_path = PROCESSED_DIR / f"respiratory_yamnet_emb_{split}.npy"
    labels_path = PROCESSED_DIR / f"respiratory_yamnet_labels_{split}.npy"
    idx_path = PROCESSED_DIR / f"respiratory_yamnet_idx_{split}.npy"
    if cache_path.exists() and labels_path.exists():
        return np.load(cache_path), np.load(labels_path), np.load(idx_path)

    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    if limit is not None:
        meta = meta.iloc[:limit].reset_index(drop=True)

    n = len(meta)
    embeddings = np.empty((n, EMBED_DIM), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    indices = np.empty(n, dtype=np.int64)

    t0 = time.time()
    for i, row in meta.iterrows():
        wav = np.load(WAV_DIR / row.split / f"{row['index']:06d}.npy")
        _, frame_embeddings, _ = yamnet(wav)
        embeddings[i] = tf.reduce_mean(frame_embeddings, axis=0).numpy()
        labels[i] = row.label_id
        indices[i] = row["index"]
        if i % 500 == 0:
            print(f"  [{split}] {i}/{n} embeddings ({time.time() - t0:.1f}s elapsed)")

    np.save(cache_path, embeddings)
    np.save(labels_path, labels)
    np.save(idx_path, indices)
    print(f"[{split}] cached {n} embeddings -> {cache_path}")
    return embeddings, labels, indices


# ---------------------------------------------------------------------------
# Classifier head on frozen embeddings
# ---------------------------------------------------------------------------
def build_head():
    inputs = layers.Input(shape=(EMBED_DIM,), name="yamnet_embedding")
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(RESP_CLASSES), activation="softmax", name="respiratory")(x)
    return Model(inputs, out, name="resp_yamnet_teacher_head")


def sparse_focal_loss(y_true, y_pred_probs, class_weights_tensor, gamma=FOCAL_GAMMA, eps=1e-7):
    y_true = tf.cast(y_true, tf.int32)
    probs = tf.clip_by_value(y_pred_probs, eps, 1.0 - eps)
    p_t = tf.gather(probs, y_true, batch_dims=1)
    alpha_t = tf.gather(class_weights_tensor, y_true)
    focal_weight = alpha_t * tf.pow(1.0 - p_t, gamma)
    loss = -focal_weight * tf.math.log(p_t)
    return tf.reduce_mean(loss)


def compute_resp_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(RESP_CLASSES)))
    normal_idx = RESP_CLASSES.index("normal")
    abnormal_idx = [RESP_CLASSES.index(c) for c in ("crackle", "wheeze", "both")]
    sp = cm[normal_idx, normal_idx] / max(cm[normal_idx].sum(), 1)
    tp_abnormal = sum(cm[i, i] for i in abnormal_idx)
    total_abnormal = sum(cm[i].sum() for i in abnormal_idx)
    se = tp_abnormal / max(total_abnormal, 1)
    return {
        "sensitivity": float(se), "specificity": float(sp),
        "score": float((se + sp) / 2), "confusion_matrix": cm.tolist(),
    }


def main(limit=None):
    RUN_DIR = run_utils.start_run(REPO_ROOT / "logs", "train_resp_teacher_yamnet")
    print("Loading YAMNet (frozen, AudioSet-pretrained)...")
    yamnet = hub.load(YAMNET_URL)

    print("Computing/loading embeddings...")
    X_train, y_train, idx_train = compute_or_load_embeddings(yamnet, "train", limit=limit)
    X_test, y_test, idx_test = compute_or_load_embeddings(yamnet, "test", limit=limit)
    print(f"Train embeddings: {X_train.shape}, Test embeddings: {X_test.shape}")

    with open(PROCESSED_DIR / "class_weights.json") as f:
        class_weights = json.load(f)
    resp_w = tf.constant([class_weights["respiratory"][c] for c in RESP_CLASSES], dtype=tf.float32)

    head = build_head()
    print(f"Teacher head params: {head.count_params():,} (on top of frozen {EMBED_DIM}-d YAMNet embeddings)")
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)) \
        .shuffle(len(y_train), reshuffle_each_iteration=True).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(128)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            probs = head(x, training=True)
            loss = sparse_focal_loss(y, probs, resp_w)
        grads = tape.gradient(loss, head.trainable_variables)
        optimizer.apply_gradients(zip(grads, head.trainable_variables))
        return loss

    best_score, best_epoch = -1.0, -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses = [float(train_step(xb, yb)) for xb, yb in train_ds]

        y_pred = []
        for xb, yb in test_ds:
            out = head(xb, training=False)
            y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
        metrics = compute_resp_metrics(y_test.tolist(), y_pred)
        elapsed = time.time() - t0

        print(f"[epoch {epoch:02d}/{EPOCHS}] loss={np.mean(losses):.4f} | "
              f"Se={metrics['sensitivity']:.3f} Sp={metrics['specificity']:.3f} "
              f"Score={metrics['score']:.3f} | ({elapsed:.1f}s)")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "metrics": metrics})

        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best_epoch = epoch
            head.save(MODELS_DIR / "resp_yamnet_teacher_best.keras")

    print(f"\nBest epoch: {best_epoch} (Score={best_score:.4f}) vs from-scratch baseline Score=0.4915")

    # Soft labels for distillation: reload best checkpoint, predict on train split
    best_head = tf.keras.models.load_model(MODELS_DIR / "resp_yamnet_teacher_best.keras")
    train_soft_probs = best_head.predict(X_train, batch_size=256, verbose=0)
    np.save(RUN_DIR / "resp_teacher_train_soft_labels.npy", train_soft_probs)
    np.save(RUN_DIR / "resp_teacher_train_idx.npy", idx_train)
    print(f"Saved teacher soft labels for {len(idx_train)} train cycles -> "
          f"{RUN_DIR}/resp_teacher_train_soft_labels.npy (aligned to {RUN_DIR}/resp_teacher_train_idx.npy)")

    with open(RUN_DIR / "resp_teacher_yamnet_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "best_score": best_score}, f, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="cap train/test cycles for a quick smoke test")
    args = parser.parse_args()
    main(limit=args.limit)
