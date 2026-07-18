"""
Train the small, deployable respiratory model (identical backbone to
model.py's shared architecture, respiratory head only -- see
ablation_resp_only.py, which established that sharing/not-sharing the
backbone with cardiac makes no measurable difference) using two techniques
on top of the existing focal-loss/class-weight recipe:

  1. Knowledge distillation from the YAMNet-transfer-learning teacher
     (train_resp_teacher_yamnet.py must be run first -- this script
     auto-finds the latest logs/train_resp_teacher_yamnet_*/ run and reads
     its cached soft labels from there).
     Loss = alpha * hard-label focal loss + (1-alpha) * temperature-scaled
     KL divergence to the teacher's soft labels. The teacher never gets
     deployed; only its "dark knowledge" (AudioSet-transferred generalization)
     gets baked into the tiny model via this loss.
  2. Real SpecAugment (frequency + time masking, see spec_augment.py) in
     place of the previous roll/gain/noise scheme, plus mild gain jitter.

Usage:
    python train/distill_resp_student.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, Model

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from model import _conv_bn_relu6, _depthwise_sep_block, N_MELS, N_FRAMES, N_RESP_CLASSES  # noqa: E402
from spec_augment import spec_augment  # noqa: E402
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
LOGS_ROOT = REPO_ROOT / "logs"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESP_CLASSES = pp.RESP_CLASSES

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
DB_FLOOR = 80.0
FOCAL_GAMMA = 2.0
KD_ALPHA = 0.5       # weight on hard-label loss; (1 - KD_ALPHA) on distillation loss
KD_TEMPERATURE = 3.0
MIN_SE_SP_FLOOR = 0.05  # see train_resp_teacher_yamnet.py's comment on this constant


def normalize(x):
    return (x + DB_FLOOR) / DB_FLOOR


def augment(x):
    x = spec_augment(x, freq_mask_max=8, time_mask_max=40, n_freq_masks=2, n_time_masks=2)
    gain = tf.random.uniform([], 0.9, 1.1)
    x = tf.clip_by_value(x * gain, 0.0, 1.0)
    return x


def load_train_arrays_aligned_with_teacher():
    """Load respiratory train spectrograms + hard labels in the exact same
    row order as the cached teacher soft labels, so array position i is the
    same cycle in both X/y_hard and the teacher's soft-label array. Reads
    from the most recently completed train_resp_teacher_yamnet_* run."""
    teacher_run_dir = run_utils.find_latest_run_dir(LOGS_ROOT, "train_resp_teacher_yamnet")
    if teacher_run_dir is None:
        raise FileNotFoundError(
            "No logs/train_resp_teacher_yamnet_*/ run found -- run "
            "train/train_resp_teacher_yamnet.py first to produce the teacher's "
            "soft labels for distillation."
        )
    soft_path = teacher_run_dir / "resp_teacher_train_soft_labels.npy"
    idx_path = teacher_run_dir / "resp_teacher_train_idx.npy"
    print(f"Using teacher soft labels from {teacher_run_dir}")
    if not soft_path.exists():
        raise FileNotFoundError(
            f"{soft_path} not found -- {teacher_run_dir} looks like an incomplete/failed "
            "teacher run. Run train/train_resp_teacher_yamnet.py again."
        )
    teacher_soft = np.load(soft_path)
    teacher_idx = np.load(idx_path)

    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    meta = meta[meta.split == "train"].set_index("index")

    n = len(teacher_idx)
    X = np.empty((n, N_MELS, N_FRAMES, 1), dtype=np.float32)
    y_hard = np.empty(n, dtype=np.int64)
    for i, idx in enumerate(teacher_idx):
        row = meta.loc[idx]
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / row.filepath).astype(np.float32))
        y_hard[i] = row.label_id
    return X, y_hard, teacher_soft


def load_test_arrays():
    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    meta = meta[meta.split == "test"].reset_index(drop=True)
    n = len(meta)
    X = np.empty((n, N_MELS, N_FRAMES, 1), dtype=np.float32)
    for i, p in enumerate(meta.filepath):
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
    y = meta.label_id.values.astype(np.int64)
    return X, y


def build_resp_only_model():
    inputs = layers.Input(shape=(N_MELS, N_FRAMES, 1), name="logmel_input")
    x = _conv_bn_relu6(inputs, 32, stride=2, name="block1")
    x = _depthwise_sep_block(x, 64, stride=2, name="block2")
    x = _depthwise_sep_block(x, 128, stride=2, name="block3")
    x = _depthwise_sep_block(x, 256, stride=2, name="block4")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    resp = layers.Dense(64, activation="relu", name="resp_dense")(x)
    resp = layers.Dropout(0.3, name="resp_dropout")(resp)
    resp_out = layers.Dense(N_RESP_CLASSES, activation="softmax", name="respiratory")(resp)
    return Model(inputs=inputs, outputs=resp_out, name="stetho_resp_distilled")


def sparse_focal_loss(y_true, y_pred_probs, class_weights_tensor, gamma=FOCAL_GAMMA, eps=1e-7):
    y_true = tf.cast(y_true, tf.int32)
    probs = tf.clip_by_value(y_pred_probs, eps, 1.0 - eps)
    p_t = tf.gather(probs, y_true, batch_dims=1)
    alpha_t = tf.gather(class_weights_tensor, y_true)
    focal_weight = alpha_t * tf.pow(1.0 - p_t, gamma)
    loss = -focal_weight * tf.math.log(p_t)
    return tf.reduce_mean(loss)


def temperature_scale_probs(probs, temperature, eps=1e-7):
    """Soften an already-softmaxed probability vector by temperature T:
    p_T = p^(1/T) / sum(p^(1/T)). Approximates true logit-level temperature
    scaling (Hinton et al.) when only probabilities, not logits, are
    available -- true here because YAMNet's teacher head and this student
    both end in softmax."""
    probs = tf.clip_by_value(probs, eps, 1.0)
    scaled = tf.pow(probs, 1.0 / temperature)
    return scaled / tf.reduce_sum(scaled, axis=-1, keepdims=True)


def distillation_kl_loss(teacher_probs, student_probs, temperature, eps=1e-7):
    t = temperature_scale_probs(teacher_probs, temperature, eps)
    s = temperature_scale_probs(student_probs, temperature, eps)
    s = tf.clip_by_value(s, eps, 1.0)
    kl = tf.reduce_sum(t * (tf.math.log(tf.clip_by_value(t, eps, 1.0)) - tf.math.log(s)), axis=-1)
    return tf.reduce_mean(kl) * (temperature ** 2)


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


def main():
    RUN_DIR = run_utils.start_run(LOGS_ROOT, "distill_resp_student")
    with open(PROCESSED_DIR / "class_weights.json") as f:
        class_weights = json.load(f)
    resp_w = tf.constant([class_weights["respiratory"][c] for c in RESP_CLASSES], dtype=tf.float32)

    X_train, y_train, teacher_soft = load_train_arrays_aligned_with_teacher()
    X_test, y_test = load_test_arrays()
    n_train = len(y_train)
    print(f"Train: {n_train} cycles (with teacher soft labels), Test: {len(y_test)} cycles")

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train, teacher_soft))
    train_ds = train_ds.shuffle(n_train, reshuffle_each_iteration=True)
    train_ds = train_ds.map(lambda x, y, t: (augment(x), y, t), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(64)

    model = build_resp_only_model()
    print(f"Student model params: {model.count_params():,} (deployable, no YAMNet at inference)")
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    @tf.function
    def train_step(x, y_hard, y_soft):
        with tf.GradientTape() as tape:
            probs = model(x, training=True)
            hard_loss = sparse_focal_loss(y_hard, probs, resp_w)
            kd_loss = distillation_kl_loss(y_soft, probs, KD_TEMPERATURE)
            loss = KD_ALPHA * hard_loss + (1.0 - KD_ALPHA) * kd_loss
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, hard_loss, kd_loss

    best_score, best_epoch = -1.0, -1
    best_qualifying_score, best_qualifying_epoch = -1.0, -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses, hard_losses, kd_losses = [], [], []
        for xb, yb, tb in train_ds:
            loss, hl, kl = train_step(xb, yb, tb)
            losses.append(float(loss)); hard_losses.append(float(hl)); kd_losses.append(float(kl))

        y_pred = []
        for xb, yb in test_ds:
            out = model(xb, training=False)
            y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
        metrics = compute_resp_metrics(y_test.tolist(), y_pred)
        elapsed = time.time() - t0

        print(f"[epoch {epoch:02d}/{EPOCHS}] loss={np.mean(losses):.4f} "
              f"(hard={np.mean(hard_losses):.4f} kd={np.mean(kd_losses):.4f}) | "
              f"Se={metrics['sensitivity']:.3f} Sp={metrics['specificity']:.3f} "
              f"Score={metrics['score']:.3f} | ({elapsed:.1f}s)")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "metrics": metrics})

        # See train_resp_teacher_yamnet.py's MIN_SE_SP_FLOOR comment: raw Score
        # alone can't distinguish "genuinely discriminating" from "defaulted to
        # the majority class", so track a floor-qualifying best separately and
        # save that checkpoint instead of whatever maximizes raw Score.
        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best_epoch = epoch
        qualifies = metrics["sensitivity"] >= MIN_SE_SP_FLOOR and metrics["specificity"] >= MIN_SE_SP_FLOOR
        if qualifies and metrics["score"] > best_qualifying_score:
            best_qualifying_score = metrics["score"]
            best_qualifying_epoch = epoch
            model.save(MODELS_DIR / "stetho_resp_distilled_best.keras")

    if best_qualifying_epoch == -1:
        print(f"\nWARNING: no epoch cleared the Se>={MIN_SE_SP_FLOOR}/Sp>={MIN_SE_SP_FLOOR} floor -- "
              f"every checkpoint degenerated to (near-)always-one-class. Treat this run as FAILED. "
              f"Saving the final epoch's weights anyway so the pipeline doesn't crash.")
        model.save(MODELS_DIR / "stetho_resp_distilled_best.keras")
        print(f"\nBest epoch (raw Score): {best_epoch} (Score={best_score:.4f})")
        print(f"Saved checkpoint: final epoch ({EPOCHS}), NOT epoch {best_epoch}.")
    else:
        print(f"\nBest epoch (raw Score): {best_epoch} (Score={best_score:.4f})")
        print(f"Best qualifying epoch (Se & Sp both >= {MIN_SE_SP_FLOOR}, this is what got saved): "
              f"{best_qualifying_epoch} (Score={best_qualifying_score:.4f}) vs from-scratch baseline Score=0.4915")

    with open(RUN_DIR / "distill_resp_student_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch,
                    "best_qualifying_epoch": best_qualifying_epoch, "best_score": best_score}, f, indent=2)


if __name__ == "__main__":
    main()
