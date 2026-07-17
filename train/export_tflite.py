"""
Export the trained Keras model to TFLite: a float32 version and a
post-training int8 quantized version (calibrated on real preprocessed
spectrograms, not random noise). Then compares both against the float
Keras model on the held-out test sets and flags any meaningful accuracy drop.

Usage:
    python train/export_tflite.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from train import normalize, compute_resp_metrics, compute_cardiac_metrics  # noqa: E402
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"

RESP_CLASSES = pp.RESP_CLASSES
CARDIAC_CLASSES = pp.CARDIAC_CLASSES
N_MELS, N_FRAMES = pp.N_MELS, pp.N_FRAMES

N_CALIB_PER_TASK = 150


def load_task_arrays(task, split):
    meta = pd.read_csv(PROCESSED_DIR / task / "metadata.csv")
    meta = meta[meta.split == split].reset_index(drop=True)
    X = np.stack([
        normalize(np.load(PROCESSED_DIR / p).astype(np.float32))[..., None]
        for p in meta.filepath
    ])
    y = meta.label_id.values.astype(np.int64)
    return X, y


def representative_dataset_gen():
    rng = np.random.default_rng(0)
    for task in ("respiratory", "cardiac"):
        meta = pd.read_csv(PROCESSED_DIR / task / "metadata.csv")
        meta = meta[meta.split == "train"].reset_index(drop=True)
        idxs = rng.choice(len(meta), size=min(N_CALIB_PER_TASK, len(meta)), replace=False)
        for i in idxs:
            arr = normalize(np.load(PROCESSED_DIR / meta.filepath[i]).astype(np.float32))
            arr = arr[None, ..., None]
            yield [arr]


def convert_float(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def convert_int8(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.float32  # keep outputs as float for easy probability comparison
    return converter.convert()


N_CLASSES_BY_TASK = {"cardiac": 2, "respiratory": 4}


def run_tflite(tflite_bytes, X, output_name, input_is_int8):
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    # TFLite conversion of a dict-output Keras model drops the semantic
    # names (outputs come back as generic "StatefulPartitionedCall_N:i"), so
    # match by the number of classes each head produces instead.
    n_classes = N_CLASSES_BY_TASK[output_name]
    out_detail = next(d for d in output_details if d["shape"][-1] == n_classes)

    preds = []
    for i in range(X.shape[0]):
        x = X[i:i + 1]
        if input_is_int8:
            scale, zero_point = input_details["quantization"]
            x = (x / scale + zero_point).astype(np.int8)
        else:
            x = x.astype(np.float32)
        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()
        out = interpreter.get_tensor(out_detail["index"])[0]
        preds.append(out)
    return np.array(preds)


def main():
    RUN_DIR = run_utils.start_run(REPO_ROOT / "logs", "export_tflite")
    model = tf.keras.models.load_model(MODELS_DIR / "stetho_model_best.keras")

    print("Converting to float32 TFLite...")
    float_tflite = convert_float(model)
    (MODELS_DIR / "stetho_model_float.tflite").write_bytes(float_tflite)
    print(f"  saved, size={len(float_tflite) / 1024:.1f} KB")

    print("Converting to int8 TFLite (calibrated on real spectrograms)...")
    int8_tflite = convert_int8(model)
    (MODELS_DIR / "stetho_model_int8.tflite").write_bytes(int8_tflite)
    print(f"  saved, size={len(int8_tflite) / 1024:.1f} KB")

    results = {}
    for task, classes, metric_fn in (
        ("respiratory", RESP_CLASSES, compute_resp_metrics),
        ("cardiac", CARDIAC_CLASSES, compute_cardiac_metrics),
    ):
        X, y = load_task_arrays(task, "test")

        keras_out = model.predict(X, verbose=0)[task]
        keras_pred = np.argmax(keras_out, axis=1)
        keras_metrics = metric_fn(y, keras_pred)

        float_out = run_tflite(float_tflite, X, task, input_is_int8=False)
        float_pred = np.argmax(float_out, axis=1)
        float_metrics = metric_fn(y, float_pred)

        int8_out = run_tflite(int8_tflite, X, task, input_is_int8=True)
        int8_pred = np.argmax(int8_out, axis=1)
        int8_metrics = metric_fn(y, int8_pred)

        results[task] = {"keras": keras_metrics, "tflite_float": float_metrics, "tflite_int8": int8_metrics}

        print(f"\n[{task}]")
        print("  keras       :", keras_metrics)
        print("  tflite_float:", float_metrics)
        print("  tflite_int8 :", int8_metrics)

    # Flag meaningful drop: >3 percentage points on the primary metric
    THRESH = 0.03
    print("\n=== Quantization impact check ===")
    for task in results:
        if task == "respiratory":
            keras_val = results[task]["keras"]["score"]
            int8_val = results[task]["tflite_int8"]["score"]
            metric_name = "Score"
        else:
            keras_val = results[task]["keras"]["accuracy"]
            int8_val = results[task]["tflite_int8"]["accuracy"]
            metric_name = "accuracy"
        drop = keras_val - int8_val
        flag = "FLAGGED - meaningful drop" if drop > THRESH else "OK"
        print(f"  {task}: keras {metric_name}={keras_val:.4f} -> int8={int8_val:.4f} (drop={drop:.4f}) [{flag}]")

    with open(RUN_DIR / "quantization_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved comparison to {RUN_DIR / 'quantization_comparison.json'}")


if __name__ == "__main__":
    main()
