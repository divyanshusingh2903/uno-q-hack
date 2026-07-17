"""
Build sanity_check/: a handful of known-good test clips (with known labels)
plus the trained model's expected outputs, so the hackathon setup can quickly
confirm on-device inference matches what we saw here before building anything
on top of it.

Usage:
    python train/make_sanity_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "preprocess"))

from train import normalize  # noqa: E402
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
OUT_DIR = REPO_ROOT / "sanity_check"
OUT_DIR.mkdir(exist_ok=True)

RESP_CLASSES = pp.RESP_CLASSES
CARDIAC_CLASSES = pp.CARDIAC_CLASSES

N_PER_TASK = {"respiratory": 3, "cardiac": 2}


def reconstruct_waveform(task, row):
    """Re-derive the exact fixed-length 16kHz waveform that was fed into the
    model for this sample, straight from the original raw file, using the
    same preprocess.py functions used at training time."""
    if task == "respiratory":
        wav_path = pp.ICBHI_DIR / row.source_file
        y_full = pp.load_audio(wav_path)
        s, e = int(row.cycle_start_s * pp.SR), int(row.cycle_end_s * pp.SR)
        y_seg = y_full[s:e]
        return pp.pad_or_crop(y_seg, pp.N_SAMPLES)
    else:
        # cardiac: locate the sub-db from the dataset field "CinC2016/training-x"
        subdb = row.dataset.split("/")[1]
        wav_path = pp.CINC_ROOT / subdb / row.source_file
        y_full = pp.load_audio(wav_path)
        windows = pp.window_recording(y_full)
        return windows[int(row.window_index)]


N_CLASSES_BY_TASK = {"cardiac": 2, "respiratory": 4}


def run_interpreter(tflite_path, x, task, input_is_int8):
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    # Dict-output Keras models lose their output names on TFLite conversion
    # (generic "StatefulPartitionedCall_N:i" names) -- match by class count.
    n_classes = N_CLASSES_BY_TASK[task]
    out_detail = next(d for d in output_details if d["shape"][-1] == n_classes)

    xi = x.copy()
    if input_is_int8:
        scale, zero_point = input_details["quantization"]
        xi = (xi / scale + zero_point).astype(np.int8)
    else:
        xi = xi.astype(np.float32)
    interpreter.set_tensor(input_details["index"], xi)
    interpreter.invoke()
    return interpreter.get_tensor(out_detail["index"])[0]


def main():
    run_utils.start_run(REPO_ROOT / "logs", "make_sanity_check")
    model = tf.keras.models.load_model(MODELS_DIR / "stetho_model_best.keras")
    float_tflite = MODELS_DIR / "stetho_model_float.tflite"
    int8_tflite = MODELS_DIR / "stetho_model_int8.tflite"

    manifest = []

    for task, classes in (("respiratory", RESP_CLASSES), ("cardiac", CARDIAC_CLASSES)):
        meta = pd.read_csv(PROCESSED_DIR / task / "metadata.csv")
        meta = meta[meta.split == "test"].reset_index(drop=True)

        # pick one clip per class where possible, up to N_PER_TASK
        picked_rows = []
        for c in classes:
            sub = meta[meta.label == c]
            if len(sub) > 0:
                picked_rows.append(sub.iloc[0])
            if len(picked_rows) >= N_PER_TASK[task]:
                break
        while len(picked_rows) < N_PER_TASK[task] and len(picked_rows) < len(meta):
            cand = meta.iloc[len(picked_rows)]
            if not any(cand.equals(r) for r in picked_rows):
                picked_rows.append(cand)

        for i, row in enumerate(picked_rows):
            y_wave = reconstruct_waveform(task, row)
            clip_name = f"{task}_{i:02d}_{row.label}"
            sf.write(str(OUT_DIR / f"{clip_name}.wav"), y_wave, pp.SR)

            logmel = pp.wav_to_logmel(y_wave)
            x = normalize(logmel)[None, ..., None].astype(np.float32)

            keras_out = model(x, training=False)[task].numpy()[0]
            float_out = run_interpreter(float_tflite, x, task, input_is_int8=False)
            int8_out = run_interpreter(int8_tflite, x, task, input_is_int8=True)

            entry = {
                "clip": f"{clip_name}.wav",
                "task": task,
                "true_label": row.label,
                "source_file": row.source_file,
                "dataset": row.dataset,
                "keras_probs": {c: float(p) for c, p in zip(classes, keras_out)},
                "keras_pred": classes[int(np.argmax(keras_out))],
                "tflite_float_probs": {c: float(p) for c, p in zip(classes, float_out)},
                "tflite_float_pred": classes[int(np.argmax(float_out))],
                "tflite_int8_probs": {c: float(p) for c, p in zip(classes, int8_out)},
                "tflite_int8_pred": classes[int(np.argmax(int8_out))],
            }
            manifest.append(entry)
            print(f"{clip_name}: true={row.label} keras={entry['keras_pred']} "
                  f"float_tflite={entry['tflite_float_pred']} int8_tflite={entry['tflite_int8_pred']}")

    with open(OUT_DIR / "expected_outputs.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {len(manifest)} sanity-check clips to {OUT_DIR}")


if __name__ == "__main__":
    main()
