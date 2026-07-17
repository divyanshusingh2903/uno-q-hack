"""
Ablation: respiratory-only training, same backbone architecture and
hyperparameters as train.py's shared multi-task model, but with the cardiac
head/task removed entirely -- no cardiac batches, no cardiac gradients ever
touch the backbone.

Purpose: isolate whether the shared-backbone multi-task setup is causing
negative transfer that hurts respiratory Score, or whether respiratory's
weak performance (Score ~0.49) is just intrinsic task/data difficulty.
Compare this run's Score directly against RESULTS.md's run 3 (0.4915).

Usage:
    CUDA_VISIBLE_DEVICES=-1 python train/ablation_resp_only.py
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
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"

RESP_CLASSES = pp.RESP_CLASSES

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
DB_FLOOR = 80.0
FOCAL_GAMMA = 2.0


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


def load_task_arrays(split):
    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    n = len(meta)
    X = np.empty((n, N_MELS, N_FRAMES, 1), dtype=np.float16)
    for i, p in enumerate(meta.filepath):
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
    y = meta.label_id.values.astype(np.int64)
    return X, y


def make_dataset(split, augment_data=False, shuffle=True):
    X, y = load_task_arrays(split)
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
        "sensitivity": float(se),
        "specificity": float(sp),
        "score": float((se + sp) / 2),
        "confusion_matrix": cm.tolist(),
    }


def build_resp_only_model():
    """Identical backbone to model.build_model(), respiratory head only --
    no cardiac head/branch exists at all, so no cardiac gradients can ever
    reach the shared conv blocks."""
    inputs = layers.Input(shape=(N_MELS, N_FRAMES, 1), name="logmel_input")
    x = _conv_bn_relu6(inputs, 32, stride=2, name="block1")
    x = _depthwise_sep_block(x, 64, stride=2, name="block2")
    x = _depthwise_sep_block(x, 128, stride=2, name="block3")
    x = _depthwise_sep_block(x, 256, stride=2, name="block4")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    resp = layers.Dense(64, activation="relu", name="resp_dense")(x)
    resp = layers.Dropout(0.3, name="resp_dropout")(resp)
    resp_out = layers.Dense(N_RESP_CLASSES, activation="softmax", name="respiratory")(resp)
    return Model(inputs=inputs, outputs=resp_out, name="stetho_resp_only")


def evaluate(model, ds):
    y_true, y_pred = [], []
    for x, y in ds:
        out = model(x, training=False)
        y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
        y_true.extend(y.numpy().tolist())
    return compute_resp_metrics(y_true, y_pred)


def main():
    RUN_DIR = run_utils.start_run(REPO_ROOT / "logs", "ablation_resp_only")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs visible: {gpus}")

    with open(PROCESSED_DIR / "class_weights.json") as f:
        class_weights = json.load(f)
    resp_w = tf.constant([class_weights["respiratory"][c] for c in RESP_CLASSES], dtype=tf.float32)
    print("Respiratory class weights:", class_weights["respiratory"])

    train_ds, n_train = make_dataset("train", augment_data=True, shuffle=True)
    test_ds, n_test = make_dataset("test", augment_data=False, shuffle=False)
    print(f"Train: {n_train} cycles, Test: {n_test} cycles")

    model = build_resp_only_model()
    print(f"Model params: {model.count_params():,} (respiratory-only, no cardiac head)")

    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            probs = model(x, training=True)
            loss = sparse_focal_loss(y, probs, resp_w)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    history = []
    best_score = -1.0
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses = []
        for xb, yb in train_ds:
            losses.append(float(train_step(xb, yb)))

        metrics = evaluate(model, test_ds)
        elapsed = time.time() - t0

        print(f"[epoch {epoch:02d}/{EPOCHS}] loss={np.mean(losses):.4f} | "
              f"Se={metrics['sensitivity']:.3f} Sp={metrics['specificity']:.3f} "
              f"Score={metrics['score']:.3f} | ({elapsed:.1f}s)")

        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "metrics": metrics, "elapsed_s": elapsed})

        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best_epoch = epoch

    with open(RUN_DIR / "ablation_resp_only_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "best_score": best_score}, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (Score={best_score:.4f})")
    print(f"Compare against shared multi-task model (RESULTS.md run 3): Score=0.4915")


if __name__ == "__main__":
    main()
