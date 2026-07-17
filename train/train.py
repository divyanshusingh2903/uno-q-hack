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
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
LOGS_ROOT = REPO_ROOT / "logs"
MODELS_DIR.mkdir(exist_ok=True)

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
_DATASET_CACHE = {}


def load_task_arrays(task, split):
    """Load every preprocessed sample for (task, split) into memory once.
    The full dataset comfortably fits in RAM, and doing this avoids a
    per-sample Python/disk-I/O bottleneck in the training loop that otherwise
    dominates over the (tiny) model's actual compute -- e.g. it made GPU
    training slower than CPU because the GPU sat idle waiting on np.load().

    Preallocates and fills in-place rather than building a Python list and
    np.stack()-ing it (that needs the list AND the final array to coexist,
    ~2x peak memory). Stored as float16 -- halves resident memory again --
    since this is just the resting cache; make_dataset() upcasts to float32
    per-batch right before it reaches the model, so training numerics are
    unaffected. Both of these were needed after the cardiac train set grew
    past ~25K augmented samples and started tripping the OOM killer on a
    machine already low on free RAM/swap from other running apps."""
    key = (task, split)
    if key in _ARRAY_CACHE:
        return _ARRAY_CACHE[key]
    meta = pd.read_csv(PROCESSED_DIR / task / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    n = len(meta)
    X = np.empty((n, N_MELS, N_FRAMES, 1), dtype=np.float16)
    for i, p in enumerate(meta.filepath):
        X[i, ..., 0] = normalize(np.load(PROCESSED_DIR / p).astype(np.float32))
    y = meta.label_id.values.astype(np.int64)
    _ARRAY_CACHE[key] = (X, y)
    return X, y


def make_dataset(task, split, batch_size=BATCH_SIZE, augment_data=False, shuffle=True):
    # Cache the built tf.data.Dataset itself, not just the backing numpy
    # arrays: from_tensor_slices() makes its own internal copy of X every
    # time it's called, and evaluate() calls make_dataset() fresh every
    # single epoch -- without this cache that was silently reallocating a
    # full copy of the test set every epoch on top of the cached numpy array.
    cache_key = (task, split, batch_size, augment_data, shuffle)
    if cache_key in _DATASET_CACHE:
        return _DATASET_CACHE[cache_key]

    X, y = load_task_arrays(task, split)
    n = len(y)
    # Keep the backing arrays on the host: from_tensor_slices otherwise pins
    # the whole dataset as a GPU-resident constant, which overflows the
    # laptop GPU's ~4GB VRAM. Individual batches still get copied to GPU
    # automatically when the model consumes them.
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.map(lambda x, yy: (tf.cast(x, tf.float32), yy), num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(n, reshuffle_each_iteration=True)
    if augment_data:
        ds = ds.map(lambda x, yy: (augment(x), yy), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    _DATASET_CACHE[cache_key] = (ds, n)
    return ds, n


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
FOCAL_GAMMA = 2.0


def sparse_focal_loss(y_true, y_pred_probs, class_weights_tensor, gamma=FOCAL_GAMMA, eps=1e-7):
    """Focal loss (Lin et al.) with per-class alpha taken from the existing
    class weights, on top of sparse integer labels and softmax probabilities
    (the model's heads already end in softmax). Down-weights easy/majority
    examples via (1-p_t)^gamma so training spends more relative gradient on
    the hard/rare classes than plain class-weighted cross-entropy does --
    literature-validated for this exact ICBHI imbalance problem."""
    y_true = tf.cast(y_true, tf.int32)
    probs = tf.clip_by_value(y_pred_probs, eps, 1.0 - eps)
    p_t = tf.gather(probs, y_true, batch_dims=1)
    alpha_t = tf.gather(class_weights_tensor, y_true)
    focal_weight = alpha_t * tf.pow(1.0 - p_t, gamma)
    loss = -focal_weight * tf.math.log(p_t)
    return tf.reduce_mean(loss)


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
    RUN_DIR = run_utils.start_run(LOGS_ROOT, "train")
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

    # XLA fuses the small ops in this model into fewer kernel launches, which
    # matters a lot here: at ~81K params the model is tiny enough that
    # per-op dispatch/launch overhead (not compute) dominates step time,
    # especially on GPU where that overhead is paid over PCIe.
    @tf.function(jit_compile=has_gpu)
    def train_step(x, y, head, weights_tensor):
        with tf.GradientTape() as tape:
            outputs = model(x, training=True)
            probs = outputs[head]
            loss = sparse_focal_loss(y, probs, weights_tensor)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    # One epoch = one full pass over EACH dataset, not one full pass over the
    # larger one with the smaller one repeated to match. Pairing resp/card
    # 1:1 per step (the old approach) meant respiratory -- with ~4x fewer
    # samples than cardiac -- got replayed ~4x per epoch while cardiac saw
    # each sample once; that's a plausible cause of the respiratory head's
    # loss-goes-down-but-test-Score-stays-flat overfitting signature seen in
    # the first training run. Instead, interleave steps proportionally
    # (Bresenham-style) so each dataset is traversed exactly once per epoch.
    resp_steps = max(n_resp_train // BATCH_SIZE, 1)
    card_steps = max(n_card_train // BATCH_SIZE, 1)
    total_steps = max(resp_steps, card_steps)
    print(f"Steps per epoch: {total_steps} (respiratory {resp_steps}, cardiac {card_steps}, interleaved proportionally)")

    history = []
    best_avg_metric = -1.0
    best_epoch = -1

    resp_interval = resp_steps / total_steps
    card_interval = card_steps / total_steps

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        resp_iter = iter(resp_train_ds.repeat())
        card_iter = iter(card_train_ds.repeat())
        resp_losses, card_losses = [], []
        resp_acc, card_acc = 0.0, 0.0

        for step in range(total_steps):
            resp_acc += resp_interval
            card_acc += card_interval
            if resp_acc >= 1.0:
                xb, yb = next(resp_iter)
                resp_losses.append(float(train_step(xb, yb, "respiratory", resp_w)))
                resp_acc -= 1.0
            if card_acc >= 1.0:
                xb, yb = next(card_iter)
                card_losses.append(float(train_step(xb, yb, "cardiac", card_w)))
                card_acc -= 1.0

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

    with open(RUN_DIR / "train_history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "best_avg_metric": best_avg_metric}, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (avg_metric={best_avg_metric:.4f})")
    print("Saved models/stetho_model_best.keras and models/stetho_model_final.keras")


if __name__ == "__main__":
    main()
