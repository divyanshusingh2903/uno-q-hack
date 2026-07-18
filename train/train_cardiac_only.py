"""
Cardiac-only training: same backbone architecture, hyperparameters,
augmentation, and focal-loss recipe as train.py's cardiac path, but with
the respiratory head/task removed entirely.

Why this exists: train.py's shared-backbone multi-task design made sense
while both heads were being trained together, but two things changed that:
(1) the respiratory-only ablation (ablation_resp_only.py) proved sharing
the backbone with cardiac has no measurable effect on respiratory Score,
and (2) the improved respiratory model now comes from a completely
different pipeline (train_resp_teacher_yamnet.py -> distill_resp_student.py)
that never touches this backbone at all. With deployment already split into
two independent models, keeping cardiac entangled in the interleaved
multi-task loop only added complexity (loading+caching respiratory data it
never uses, interleaving bookkeeping) for zero benefit. This script is
train.py's cardiac path with that complexity removed -- not a different
recipe, so cardiac's already-near-SOTA result (Score~0.87, see RESULTS.md)
shouldn't move.

Usage:
    python train/train_cardiac_only.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, accuracy_score
from tensorflow.keras import layers, Model

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from model import _conv_bn_relu6, _depthwise_sep_block, N_MELS, N_FRAMES, N_CARDIAC_CLASSES  # noqa: E402
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

CARDIAC_CLASSES = pp.CARDIAC_CLASSES

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
DB_FLOOR = 80.0
FOCAL_GAMMA = 2.0


# ---------------------------------------------------------------------------
# Data pipeline -- identical to train.py's normalize()/augment(), just
# scoped to cardiac only
# ---------------------------------------------------------------------------
def normalize(x):
    return (x + DB_FLOOR) / DB_FLOOR


def augment(x):
    shift = tf.random.uniform([], -30, 31, dtype=tf.int32)
    x = tf.roll(x, shift, axis=1)
    fshift = tf.random.uniform([], -2, 3, dtype=tf.int32)
    x = tf.roll(x, fshift, axis=0)
    gain = tf.random.uniform([], 0.9, 1.1)
    x = x * gain
    noise = tf.random.normal(tf.shape(x), stddev=0.02)
    x = x + noise
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x


def load_cardiac_arrays(split):
    meta = pd.read_csv(PROCESSED_DIR / "cardiac" / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    n = len(meta)
    X = np.empty((n, N_MELS, N_FRAMES, 1), dtype=np.float32)
    for i, p in enumerate(meta.filepath):
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
    y = meta.label_id.values.astype(np.int64)
    return X, y


def make_dataset(split, augment_data, shuffle):
    X, y = load_cardiac_arrays(split)
    n = len(y)
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.map(lambda x, yy: (tf.cast(x, tf.float32), yy), num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(n, reshuffle_each_iteration=True)
    if augment_data:
        ds = ds.map(lambda x, yy: (augment(x), yy), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE if augment_data else 64)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, n


# ---------------------------------------------------------------------------
# Model -- identical backbone + cardiac head to model.py's build_model(),
# minus the respiratory head/branch
# ---------------------------------------------------------------------------
def build_cardiac_only_model():
    inputs = layers.Input(shape=(N_MELS, N_FRAMES, 1), name="logmel_input")
    x = _conv_bn_relu6(inputs, 32, stride=2, name="block1")
    x = _depthwise_sep_block(x, 64, stride=2, name="block2")
    x = _depthwise_sep_block(x, 128, stride=2, name="block3")
    x = _depthwise_sep_block(x, 256, stride=2, name="block4")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    card = layers.Dense(64, activation="relu", name="cardiac_dense")(x)
    card = layers.Dropout(0.3, name="cardiac_dropout")(card)
    card_out = layers.Dense(N_CARDIAC_CLASSES, activation="softmax", name="cardiac")(card)
    return Model(inputs=inputs, outputs=card_out, name="stetho_cardiac_only")


def sparse_focal_loss(y_true, y_pred_probs, class_weights_tensor, gamma=FOCAL_GAMMA, eps=1e-7):
    y_true = tf.cast(y_true, tf.int32)
    probs = tf.clip_by_value(y_pred_probs, eps, 1.0 - eps)
    p_t = tf.gather(probs, y_true, batch_dims=1)
    alpha_t = tf.gather(class_weights_tensor, y_true)
    focal_weight = alpha_t * tf.pow(1.0 - p_t, gamma)
    loss = -focal_weight * tf.math.log(p_t)
    return tf.reduce_mean(loss)


def compute_cardiac_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CARDIAC_CLASSES)))
    return {"accuracy": float(acc), "confusion_matrix": cm.tolist()}


def main():
    RUN_DIR = run_utils.start_run(REPO_ROOT / "logs", "train_cardiac_only")

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs visible: {gpus}")

    with open(PROCESSED_DIR / "class_weights.json") as f:
        class_weights = json.load(f)
    card_w = tf.constant([class_weights["cardiac"][c] for c in CARDIAC_CLASSES], dtype=tf.float32)
    print("Cardiac class weights:", class_weights["cardiac"])

    train_ds, n_train = make_dataset("train", augment_data=True, shuffle=True)
    test_ds, n_test = make_dataset("test", augment_data=False, shuffle=False)
    print(f"Train: {n_train} windows, Test: {n_test} windows")

    model = build_cardiac_only_model()
    print(f"Model params: {model.count_params():,} (cardiac-only, no respiratory head)")

    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            probs = model(x, training=True)
            loss = sparse_focal_loss(y, probs, card_w)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    history = []
    best_acc, best_epoch = -1.0, -1

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses = []
        for xb, yb in train_ds:
            losses.append(float(train_step(xb, yb)))

        y_pred = []
        y_true = []
        for xb, yb in test_ds:
            out = model(xb, training=False)
            y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
            y_true.extend(yb.numpy().tolist())
        metrics = compute_cardiac_metrics(y_true, y_pred)
        elapsed = time.time() - t0

        print(f"[epoch {epoch:02d}/{EPOCHS}] loss={np.mean(losses):.4f} | "
              f"accuracy={metrics['accuracy']:.3f} | ({elapsed:.1f}s)")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "metrics": metrics, "elapsed_s": elapsed})

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_epoch = epoch
            model.save(MODELS_DIR / "stetho_cardiac_only_best.keras")

    model.save(MODELS_DIR / "stetho_cardiac_only_final.keras")

    with open(RUN_DIR / "train_cardiac_only_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "best_accuracy": best_acc}, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (accuracy={best_acc:.4f})")
    print("Saved models/stetho_cardiac_only_best.keras and models/stetho_cardiac_only_final.keras")


if __name__ == "__main__":
    main()
