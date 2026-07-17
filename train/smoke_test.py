"""
Quick end-to-end sanity check before committing to a full training run:
- confirms TF sees the GPU (if present) and memory growth is set
- runs a dummy forward pass through the model to check tensor shapes
- runs a few real alternating train_steps on real preprocessed data
- runs eval on a slice of the test sets

Usage:
    python train/smoke_test.py
"""
import sys
import time
from pathlib import Path

import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from model import build_model  # noqa: E402
import train as T  # noqa: E402


def main():
    has_gpu = T.configure_gpu()
    print("GPU devices:", tf.config.list_physical_devices("GPU"))

    resp_ds, n_resp = T.make_dataset("respiratory", "train", batch_size=8, augment_data=True, shuffle=True)
    card_ds, n_card = T.make_dataset("cardiac", "train", batch_size=8, augment_data=True, shuffle=True)
    print(f"n_resp_train={n_resp} n_card_train={n_card}")

    model = build_model()
    print(f"Model params: {model.count_params():,}")

    optimizer = tf.keras.optimizers.Adam(1e-3)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    resp_w = tf.constant([1.0, 1.0, 1.0, 1.0], dtype=tf.float32)
    card_w = tf.constant([1.0, 1.0], dtype=tf.float32)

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

    resp_it = iter(resp_ds.repeat())
    card_it = iter(card_ds.repeat())

    # warmup (triggers tf.function tracing / GPU kernel compile)
    xb, yb = next(resp_it)
    train_step(xb, yb, "respiratory", resp_w)
    xb, yb = next(card_it)
    train_step(xb, yb, "cardiac", card_w)

    N = 10
    t0 = time.time()
    for i in range(N):
        xb, yb = next(resp_it)
        l1 = train_step(xb, yb, "respiratory", resp_w)
        xb, yb = next(card_it)
        l2 = train_step(xb, yb, "cardiac", card_w)
    elapsed = time.time() - t0
    print(f"{N} step-pairs in {elapsed:.2f}s ({elapsed/N*1000:.1f}ms/pair) on {'GPU' if has_gpu else 'CPU'}")
    print(f"last resp_loss={float(l1):.4f} last card_loss={float(l2):.4f}")

    print("Running eval on test sets...")
    resp_metrics, n = T.evaluate(model, "respiratory", "test")
    print("respiratory metrics:", resp_metrics, "n=", n)
    card_metrics, n = T.evaluate(model, "cardiac", "test")
    print("cardiac metrics:", card_metrics, "n=", n)

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
