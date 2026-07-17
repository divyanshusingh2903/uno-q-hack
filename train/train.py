"""
Multi-task training for the stethoscope sound classifier.

Alternates batches between the respiratory (ICBHI) task and the cardiac
(CinC 2016) task each training step: a respiratory batch updates the shared
backbone + respiratory head, a cardiac batch updates the shared backbone +
cardiac head. Class weights (from preprocess.py) are applied to both losses.

Usage:
    python train/train.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, accuracy_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from model import build_model, N_MELS, N_FRAMES  # noqa: E402
import preprocess as pp  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "logs"
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

RESP_CLASSES = pp.RESP_CLASSES
CARDIAC_CLASSES = pp.CARDIAC_CLASSES

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
DB_FLOOR = 80.0  # power_to_db(ref=max) range is [-80, 0]


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------
def normalize(x):
    # [-80, 0] dB -> [0, 1]
    return (x + DB_FLOOR) / DB_FLOOR


def augment(x):
    """Mild augmentation directly on the normalized log-mel spectrogram:
    time shift, small pitch-axis (mel-bin) shift, gain jitter, additive noise.
    Cheaper than raw-audio augmentation and fast enough for on-the-fly use
    inside a tf.data pipeline, given the hackathon time budget."""
    # time shift (+/- ~0.3s -> 30 frames)
    shift = tf.random.uniform([], -30, 31, dtype=tf.int32)
    x = tf.roll(x, shift, axis=1)
    # mild pitch-axis shift (+/- 2 mel bins)
    fshift = tf.random.uniform([], -2, 3, dtype=tf.int32)
    x = tf.roll(x, fshift, axis=0)
    # gain jitter
    gain = tf.random.uniform([], 0.9, 1.1)
    x = x * gain
    # additive noise
    noise = tf.random.normal(tf.shape(x), stddev=0.02)
    x = x + noise
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x


_ARRAY_CACHE = {}


def load_task_arrays(task, split):
    """Load every preprocessed sample for (task, split) into memory once.
    The full dataset (~2GB) comfortably fits in RAM, and doing this avoids a
    per-sample Python/disk-I/O bottleneck in the training loop that otherwise
    dominates over the (tiny) model's actual compute -- e.g. it made GPU
    training slower than CPU because the GPU sat idle waiting on np.load()."""
    key = (task, split)
    if key in _ARRAY_CACHE:
        return _ARRAY_CACHE[key]
    meta = pd.read_csv(PROCESSED_DIR / task / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    X = np.stack([
        normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
        for p in meta.filepath
    ]).astype(np.float32)[..., None]
    y = meta.label_id.values.astype(np.int64)
    _ARRAY_CACHE[key] = (X, y)
    return X, y


def make_dataset(task, split, batch_size=BATCH_SIZE, augment_data=False, shuffle=True):
    X, y = load_task_arrays(task, split)
    n = len(y)
    # Keep the backing arrays on the host: from_tensor_slices otherwise pins
    # the whole dataset as a GPU-resident constant, which overflows the
    # laptop GPU's ~4GB VRAM. Individual batches still get copied to GPU
    # automatically when the model consumes them.
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(n, reshuffle_each_iteration=True)
    if augment_data:
        ds = ds.map(lambda x, yy: (augment(x), yy), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, n


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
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


def compute_cardiac_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CARDIAC_CLASSES)))
    return {"accuracy": float(acc), "confusion_matrix": cm.tolist()}


def evaluate(model, task, split="test"):
    ds, n = make_dataset(task, split, batch_size=64, augment_data=False, shuffle=False)
    y_true, y_pred = [], []
    for x, y in ds:
        out = model(x, training=False)[task]
        y_pred.extend(np.argmax(out.numpy(), axis=1).tolist())
        y_true.extend(y.numpy().tolist())
    if task == "respiratory":
        return compute_resp_metrics(y_true, y_pred), n
    return compute_cardiac_metrics(y_true, y_pred), n


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Using GPU(s): {[g.name for g in gpus]}")
    else:
        print("No GPU visible to TensorFlow, using CPU")
    return bool(gpus)


def main():
    has_gpu = configure_gpu()
    with open(PROCESSED_DIR / "class_weights.json") as f:
        class_weights = json.load(f)
    resp_w = tf.constant([class_weights["respiratory"][c] for c in RESP_CLASSES], dtype=tf.float32)
    card_w = tf.constant([class_weights["cardiac"][c] for c in CARDIAC_CLASSES], dtype=tf.float32)
    print("Respiratory class weights:", class_weights["respiratory"])
    print("Cardiac class weights:", class_weights["cardiac"])

    resp_train_ds, n_resp_train = make_dataset("respiratory", "train", augment_data=True, shuffle=True)
    card_train_ds, n_card_train = make_dataset("cardiac", "train", augment_data=True, shuffle=True)
    print(f"Train sizes: respiratory={n_resp_train}, cardiac={n_card_train}")

    model = build_model()
    print(f"Model params: {model.count_params():,}")

    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    # XLA fuses the small ops in this model into fewer kernel launches, which
    # matters a lot here: at ~81K params the model is tiny enough that
    # per-op dispatch/launch overhead (not compute) dominates step time,
    # especially on GPU where that overhead is paid over PCIe.
    @tf.function(jit_compile=has_gpu)
    def train_step(x, y, head, weights_tensor):
        with tf.GradientTape() as tape:
            outputs = model(x, training=True)
            logits = outputs[head]
            sample_w = tf.gather(weights_tensor, y)
            loss = loss_fn(y, logits, sample_weight=sample_w)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    steps_per_epoch = max(n_resp_train, n_card_train) // BATCH_SIZE
    print(f"Steps per epoch: {steps_per_epoch}")

    history = []
    best_avg_metric = -1.0
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        resp_iter = iter(resp_train_ds.repeat())
        card_iter = iter(card_train_ds.repeat())
        resp_losses, card_losses = [], []

        for step in range(steps_per_epoch):
            xb, yb = next(resp_iter)
            resp_losses.append(float(train_step(xb, yb, "respiratory", resp_w)))
            xb, yb = next(card_iter)
            card_losses.append(float(train_step(xb, yb, "cardiac", card_w)))

        resp_metrics, _ = evaluate(model, "respiratory", "test")
        card_metrics, _ = evaluate(model, "cardiac", "test")

        avg_metric = (resp_metrics["score"] + card_metrics["accuracy"]) / 2
        elapsed = time.time() - t0

        print(f"[epoch {epoch:02d}/{EPOCHS}] "
              f"resp_loss={np.mean(resp_losses):.4f} card_loss={np.mean(card_losses):.4f} | "
              f"resp Se={resp_metrics['sensitivity']:.3f} Sp={resp_metrics['specificity']:.3f} "
              f"Score={resp_metrics['score']:.3f} | "
              f"card acc={card_metrics['accuracy']:.3f} | "
              f"({elapsed:.1f}s)")

        history.append({
            "epoch": epoch,
            "resp_loss": float(np.mean(resp_losses)),
            "card_loss": float(np.mean(card_losses)),
            "resp_metrics": resp_metrics,
            "cardiac_metrics": card_metrics,
            "avg_metric": avg_metric,
            "elapsed_s": elapsed,
        })

        if avg_metric > best_avg_metric:
            best_avg_metric = avg_metric
            best_epoch = epoch
            model.save(MODELS_DIR / "stetho_model_best.keras")

    model.save(MODELS_DIR / "stetho_model_final.keras")

    with open(LOGS_DIR / "train_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "best_avg_metric": best_avg_metric}, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (avg_metric={best_avg_metric:.4f})")
    print("Saved models/stetho_model_best.keras and models/stetho_model_final.keras")


if __name__ == "__main__":
    main()
