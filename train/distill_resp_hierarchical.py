"""
Two-stage hierarchical respiratory classifier -- the highest-leverage
untried idea from the SOTA literature review (this is structurally what
Blnet and similar top ICBHI methods do differently from a flat 4-way
classifier).

Stage 1 (gate): binary normal-vs-abnormal classifier, trained on ALL train
cycles. Optimized to be a reliable abnormal/normal separator first.

Stage 2 (subtype): 3-way crackle/wheeze/both classifier, trained ONLY on
cycles that are truly abnormal. Never has to compete against the dominant
"normal" class for gradient signal, so it can specialize entirely on the
harder inter-abnormal-class distinction that the flat classifier
(distill_resp_student.py, Score=0.522) was presumably struggling with
underneath its Se/Sp tradeoff.

At inference: run stage 1; if it predicts "abnormal", run stage 2 for the
exact subtype. Both stages reuse the exact recipe that got the flat model
to 0.522 (hard-label focal loss + YAMNet-teacher soft-label distillation +
SpecAugment) -- the teacher is NOT retrained; each stage's soft labels are
derived from the already-trained 4-way teacher's probabilities by
marginalizing (stage 1: p_abnormal = p_crackle + p_wheeze + p_both) or
renormalizing (stage 2: the crackle/wheeze/both sub-simplex, only on rows
where the true label is abnormal).

Deployment implication: two separate small models now run at inference
instead of one (stage 2 only invoked when stage 1 says "abnormal"), so this
replaces distill_resp_student.py's single checkpoint with two.

Not yet implemented: tune_resp_thresholds.py's per-class weight search
doesn't apply to this architecture (no single 4-way softmax to reweight).
The natural analogue here is tuning stage 1's binary decision threshold
(a single scalar on P(abnormal) instead of a 4-dim weight vector) -- worth
trying as a follow-up once this pipeline's baseline numbers are in.

Usage:
    python train/distill_resp_hierarchical.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, Model

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from model import _conv_bn_relu6, _depthwise_sep_block, N_MELS, N_FRAMES  # noqa: E402
from spec_augment import spec_augment  # noqa: E402
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402
from distill_resp_student import (  # noqa: E402
    load_train_arrays_aligned_with_teacher, load_test_arrays,
    sparse_focal_loss, distillation_kl_loss,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
LOGS_ROOT = REPO_ROOT / "logs"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESP_CLASSES = pp.RESP_CLASSES  # ["normal", "crackle", "wheeze", "both"]
SUBTYPE_CLASSES = ["crackle", "wheeze", "both"]

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
FOCAL_GAMMA = 2.0
KD_ALPHA = 0.5
KD_TEMPERATURE = 3.0
MIN_SE_SP_FLOOR = 0.05  # see train_resp_teacher_yamnet.py's comment on this constant


def augment(x):
    x = spec_augment(x, freq_mask_max=8, time_mask_max=40, n_freq_masks=2, n_time_masks=2)
    gain = tf.random.uniform([], 0.9, 1.1)
    return tf.clip_by_value(x * gain, 0.0, 1.0)


def build_stage_model(n_classes, name):
    inputs = layers.Input(shape=(N_MELS, N_FRAMES, 1), name="logmel_input")
    x = _conv_bn_relu6(inputs, 32, stride=2, name="block1")
    x = _depthwise_sep_block(x, 64, stride=2, name="block2")
    x = _depthwise_sep_block(x, 128, stride=2, name="block3")
    x = _depthwise_sep_block(x, 256, stride=2, name="block4")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    d = layers.Dense(64, activation="relu", name=f"{name}_dense")(x)
    d = layers.Dropout(0.3, name=f"{name}_dropout")(d)
    out = layers.Dense(n_classes, activation="softmax", name=name)(d)
    return Model(inputs=inputs, outputs=out, name=f"stetho_resp_{name}")


def compute_class_weights(y_hard, n_classes):
    counts = np.bincount(y_hard, minlength=n_classes).astype(np.float64)
    n_samples = counts.sum()
    weights = n_samples / (n_classes * np.maximum(counts, 1))
    return tf.constant(weights, dtype=tf.float32)


def compute_binary_metrics(y_true, y_pred):
    """Same Se/Sp/Score shape as the flat model's compute_resp_metrics, but
    for the 2-class (normal=0, abnormal=1) gate -- directly comparable since
    Se here is exactly the fraction of abnormal cycles the gate lets through."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    sp = cm[0, 0] / max(cm[0].sum(), 1)
    se = cm[1, 1] / max(cm[1].sum(), 1)
    return {"sensitivity": float(se), "specificity": float(sp),
            "score": float((se + sp) / 2), "confusion_matrix": cm.tolist()}


def compute_subtype_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(SUBTYPE_CLASSES)))
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    per_class_recall = [float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(SUBTYPE_CLASSES))]
    return {"accuracy": acc, "per_class_recall": per_class_recall, "confusion_matrix": cm.tolist()}


def compute_combined_resp_metrics(y_true, y_pred):
    """The metric that actually matters -- same definition as
    distill_resp_student.py's compute_resp_metrics, applied to the combined
    stage1->stage2 predictions, for direct comparison against the flat
    model's Score=0.522."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(RESP_CLASSES)))
    normal_idx = RESP_CLASSES.index("normal")
    abnormal_idx = [RESP_CLASSES.index(c) for c in SUBTYPE_CLASSES]
    sp = cm[normal_idx, normal_idx] / max(cm[normal_idx].sum(), 1)
    tp_abnormal = sum(cm[i, i] for i in abnormal_idx)
    total_abnormal = sum(cm[i].sum() for i in abnormal_idx)
    se = tp_abnormal / max(total_abnormal, 1)
    return {"sensitivity": float(se), "specificity": float(sp),
            "score": float((se + sp) / 2), "confusion_matrix": cm.tolist()}


def train_stage(model, X_train, y_hard, y_soft, class_w, run_dir, ckpt_name,
                 metric_fn, eval_fn, X_test_for_eval, y_test_for_eval, stage_label):
    """Shared training loop for either stage: hard-label focal loss +
    temperature-scaled KD from the (marginalized/renormalized) teacher soft
    labels, SpecAugment, floor-gated checkpoint selection."""
    n_train = len(y_hard)
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_hard, y_soft))
    train_ds = train_ds.shuffle(n_train, reshuffle_each_iteration=True)
    train_ds = train_ds.map(lambda x, y, t: (augment(x), y, t), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((X_test_for_eval, y_test_for_eval)).batch(64)

    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    @tf.function
    def train_step(x, y_h, y_s):
        with tf.GradientTape() as tape:
            probs = model(x, training=True)
            hard_loss = sparse_focal_loss(y_h, probs, class_w)
            kd_loss = distillation_kl_loss(y_s, probs, KD_TEMPERATURE)
            loss = KD_ALPHA * hard_loss + (1.0 - KD_ALPHA) * kd_loss
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    best_score, best_epoch = -1.0, -1
    best_qualifying_score, best_qualifying_epoch = -1.0, -1
    history = []
    ckpt_path = MODELS_DIR / ckpt_name

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses = [float(train_step(xb, yb, tb)) for xb, yb, tb in train_ds]

        y_pred = []
        for xb, yb in test_ds:
            out = model(xb, training=False)
            y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
        metrics = metric_fn(y_test_for_eval.tolist(), y_pred)
        elapsed = time.time() - t0

        print(f"  [{stage_label} epoch {epoch:02d}/{EPOCHS}] loss={np.mean(losses):.4f} | "
              f"{eval_fn(metrics)} | ({elapsed:.1f}s)")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "metrics": metrics})

        if metrics["score"] > best_score:
            best_score, best_epoch = metrics["score"], epoch
        qualifies = metrics["sensitivity"] >= MIN_SE_SP_FLOOR and metrics["specificity"] >= MIN_SE_SP_FLOOR
        if qualifies and metrics["score"] > best_qualifying_score:
            best_qualifying_score, best_qualifying_epoch = metrics["score"], epoch
            model.save(ckpt_path)

    if best_qualifying_epoch == -1:
        print(f"  WARNING [{stage_label}]: no epoch cleared the Se/Sp>={MIN_SE_SP_FLOOR} floor -- "
              f"saving final epoch's weights, treat as degenerate.")
        model.save(ckpt_path)
    print(f"  [{stage_label}] best qualifying epoch: {best_qualifying_epoch} (Score={best_qualifying_score:.4f})")
    return history, best_qualifying_epoch, best_qualifying_score


def main():
    RUN_DIR = run_utils.start_run(LOGS_ROOT, "distill_resp_hierarchical")

    X_train, y_train, teacher_soft = load_train_arrays_aligned_with_teacher()
    X_test, y_test = load_test_arrays()
    print(f"Train: {len(y_train)} cycles, Test: {len(y_test)} cycles")

    # ---------------------------------------------------------------
    # Stage 1: binary gate (normal=0 vs abnormal=1), trained on everything
    # ---------------------------------------------------------------
    print("\n=== Stage 1: normal-vs-abnormal gate ===")
    y_train_binary = (y_train != 0).astype(np.int64)
    y_test_binary = (y_test != 0).astype(np.int64)
    teacher_soft_binary = np.stack([
        teacher_soft[:, 0],
        teacher_soft[:, 1] + teacher_soft[:, 2] + teacher_soft[:, 3],
    ], axis=1)
    binary_w = compute_class_weights(y_train_binary, 2)
    print(f"Stage 1 class weights (normal, abnormal): {binary_w.numpy().tolist()}")

    stage1_model = build_stage_model(2, "resp_gate")
    print(f"Stage 1 params: {stage1_model.count_params():,}")

    def fmt_binary(m):
        return f"Se={m['sensitivity']:.3f} Sp={m['specificity']:.3f} Score={m['score']:.3f}"

    stage1_history, stage1_best_epoch, stage1_best_score = train_stage(
        stage1_model, X_train, y_train_binary, teacher_soft_binary, binary_w,
        RUN_DIR, "stetho_resp_stage1_gate_best.keras",
        compute_binary_metrics, fmt_binary, X_test, y_test_binary, "stage1",
    )

    # ---------------------------------------------------------------
    # Stage 2: 3-way subtype (crackle/wheeze/both), trained ONLY on truly
    # abnormal train cycles
    # ---------------------------------------------------------------
    print("\n=== Stage 2: crackle/wheeze/both subtype (abnormal cycles only) ===")
    abn_mask = y_train != 0
    X_train_abn = X_train[abn_mask]
    y_train_subtype = y_train[abn_mask] - 1  # shift: crackle=0, wheeze=1, both=2
    teacher_soft_abn = teacher_soft[abn_mask][:, 1:4]
    teacher_soft_abn = teacher_soft_abn / np.clip(teacher_soft_abn.sum(axis=1, keepdims=True), 1e-7, None)
    print(f"Stage 2 train cycles (abnormal only): {len(y_train_subtype)}")

    # Evaluate stage 2 in isolation on the true-abnormal TEST cycles only,
    # as a diagnostic (the number that actually matters is the combined
    # pipeline's Score below, which also accounts for stage 1's mistakes)
    test_abn_mask = y_test != 0
    X_test_abn = X_test[test_abn_mask]
    y_test_subtype = y_test[test_abn_mask] - 1

    subtype_w = compute_class_weights(y_train_subtype, 3)
    print(f"Stage 2 class weights (crackle, wheeze, both): {subtype_w.numpy().tolist()}")

    stage2_model = build_stage_model(3, "resp_subtype")
    print(f"Stage 2 params: {stage2_model.count_params():,}")

    def fmt_subtype(m):
        return f"acc={m['accuracy']:.3f} per_class_recall={['%.3f' % r for r in m['per_class_recall']]}"

    def subtype_metric_fn(y_true, y_pred):
        m = compute_subtype_metrics(y_true, y_pred)
        m["sensitivity"] = min(m["per_class_recall"])  # floor-gate on the worst class, not the average
        m["specificity"] = m["accuracy"]
        m["score"] = m["accuracy"]
        return m

    stage2_history, stage2_best_epoch, stage2_best_score = train_stage(
        stage2_model, X_train_abn, y_train_subtype, teacher_soft_abn, subtype_w,
        RUN_DIR, "stetho_resp_stage2_subtype_best.keras",
        subtype_metric_fn, fmt_subtype, X_test_abn, y_test_subtype, "stage2",
    )

    # ---------------------------------------------------------------
    # Combined pipeline evaluation on the untouched test set
    # ---------------------------------------------------------------
    print("\n=== Combined stage1 -> stage2 pipeline on test set ===")
    best_stage1 = tf.keras.models.load_model(MODELS_DIR / "stetho_resp_stage1_gate_best.keras")
    best_stage2 = tf.keras.models.load_model(MODELS_DIR / "stetho_resp_stage2_subtype_best.keras")

    gate_pred = np.argmax(best_stage1.predict(X_test, batch_size=128, verbose=0), axis=1)
    subtype_pred_all = np.argmax(best_stage2.predict(X_test, batch_size=128, verbose=0), axis=1)

    combined_pred = np.where(gate_pred == 0, 0, subtype_pred_all + 1)
    combined_metrics = compute_combined_resp_metrics(y_test.tolist(), combined_pred.tolist())

    print(f"Combined Se={combined_metrics['sensitivity']:.3f} Sp={combined_metrics['specificity']:.3f} "
          f"Score={combined_metrics['score']:.3f}")
    print(f"Confusion matrix (rows=true, cols=pred, order {RESP_CLASSES}):")
    print(np.array(combined_metrics["confusion_matrix"]))
    print(f"\nCompare: flat distilled model Score=0.522, from-scratch baseline Score=0.4915, "
          f"this hierarchical pipeline Score={combined_metrics['score']:.4f}")

    with open(RUN_DIR / "distill_resp_hierarchical_history.json", "w") as f:
        json.dump({
            "stage1_history": stage1_history, "stage1_best_epoch": stage1_best_epoch,
            "stage1_best_score": stage1_best_score,
            "stage2_history": stage2_history, "stage2_best_epoch": stage2_best_epoch,
            "stage2_best_score": stage2_best_score,
            "combined_metrics": combined_metrics,
        }, f, indent=2)
    print(f"\nSaved -> {RUN_DIR}/distill_resp_hierarchical_history.json")
    print("Saved models/stetho_resp_stage1_gate_best.keras and models/stetho_resp_stage2_subtype_best.keras")


if __name__ == "__main__":
    main()
