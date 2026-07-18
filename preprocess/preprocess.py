"""
Shared preprocessing for the stethoscope sound classifier.

Reusable/importable: the same `wav_to_logmel` function used to build the
training set must be run on-device at inference time, so keep it dependency-light
(numpy + librosa only) and side-effect free.

Run as a script to (re)build the full processed dataset from the raw
ICBHI 2017 + PhysioNet/CinC 2016 directories:

    python preprocess/preprocess.py
"""
import csv
import json
import random
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

import run_utils

# ---------------------------------------------------------------------------
# Constants shared between training-time preprocessing and on-device inference
# ---------------------------------------------------------------------------
SR = 16000
N_MELS = 64
N_FFT = int(0.025 * SR)   # 25ms window -> 400 samples
HOP = int(0.010 * SR)     # 10ms hop -> 160 samples
DURATION_S = 4.0
N_SAMPLES = int(DURATION_S * SR)  # 64000
N_FRAMES = 1 + N_SAMPLES // HOP   # 401, librosa center=True framing

REPO_ROOT = Path(__file__).resolve().parent.parent
ICBHI_DIR = REPO_ROOT / "data" / "raw" / "ICBHI_final_database"
CINC_ROOT = REPO_ROOT / "data" / "raw" / "physionet.org" / "files" / "challenge-2016" / "1.0.0"
OUT_DIR = REPO_ROOT / "data" / "processed"

RESP_CLASSES = ["normal", "crackle", "wheeze", "both"]
CARDIAC_CLASSES = ["normal", "abnormal"]

SEED = 42

# HF_Lung_V1 (see preprocess_hf_lung.py) was recorded at 4kHz -- upsampled to
# 16kHz for pipeline compatibility, but that's pure interpolation, not real
# bandwidth. Left alone, ICBHI's genuine content above ~2kHz becomes a
# trivial "which dataset is this" shortcut for anything trained on the
# pooled data. HF_LUNG_BANDLIMIT_HZ band-limits ICBHI's TRAIN cycles only
# (never test, so the reported Score stays evaluated on real, unmodified
# ICBHI audio) to remove that shortcut. Used by build_respiratory_dataset()
# below and by augment_respiratory.py's augment_once().
HF_LUNG_BANDLIMIT_HZ = 2000


# ---------------------------------------------------------------------------
# Core audio -> log-mel pipeline (must match on-device implementation exactly)
# ---------------------------------------------------------------------------
def load_audio(path, sr=SR):
    """Load any wav file, resample to 16kHz mono."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def pad_or_crop(y, n_samples=N_SAMPLES):
    """Fix raw waveform to exactly n_samples: zero-pad at the end if short,
    center-crop if long."""
    if len(y) < n_samples:
        return np.pad(y, (0, n_samples - len(y)), mode="constant")
    if len(y) > n_samples:
        start = (len(y) - n_samples) // 2
        return y[start:start + n_samples]
    return y


def low_pass_filter(y, sr=SR, cutoff_hz=HF_LUNG_BANDLIMIT_HZ, order=6):
    """Zero-phase Butterworth low-pass (sosfiltfilt avoids the phase
    distortion a plain causal filter would introduce). Used to band-limit
    ICBHI train audio to match HF_Lung_V1's native ~2kHz bandwidth -- see
    HF_LUNG_BANDLIMIT_HZ above for why."""
    sos = butter(order, cutoff_hz, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def wav_to_logmel(y, sr=SR):
    """Raw waveform (already fixed-length) -> (N_MELS, N_FRAMES) float32 log-mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    return logmel.astype(np.float32)


def preprocess_clip(y_raw, sr=SR):
    """Full pipeline from a raw (variable-length, already resampled) waveform
    to the fixed-shape model input. This is the exact function to reuse on-device."""
    y = pad_or_crop(y_raw, N_SAMPLES)
    return wav_to_logmel(y, sr)


# ---------------------------------------------------------------------------
# ICBHI respiratory cycle extraction
# ---------------------------------------------------------------------------
def parse_icbhi_annotation(txt_path):
    cycles = []
    with open(txt_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            start, end, crackle, wheeze = float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3])
            cycles.append((start, end, crackle, wheeze))
    return cycles


def cycle_label(crackle, wheeze):
    if crackle and wheeze:
        return "both"
    if crackle:
        return "crackle"
    if wheeze:
        return "wheeze"
    return "normal"


def patient_id_from_filename(fname):
    return fname.split("_")[0]


def build_respiratory_dataset(band_limit_train=False):
    wav_files = sorted(ICBHI_DIR.glob("*.wav"))
    print(f"[ICBHI] found {len(wav_files)} wav files")

    # Official train/test split file: not present in this copy of the dataset
    # (checked in Task 1 - no diagnosis or split file anywhere under data/raw).
    # Fall back to a patient-level random 80/20 split (matches the cardiac
    # split below) so cycles from the same patient never appear in both
    # train and test.
    patients = sorted({patient_id_from_filename(f.stem) for f in wav_files})
    rng = random.Random(SEED)
    rng.shuffle(patients)
    n_train = round(len(patients) * 0.8)
    train_patients = set(patients[:n_train])
    print(f"[ICBHI] {len(patients)} unique patients -> {len(train_patients)} train / "
          f"{len(patients) - len(train_patients)} test (patient-level 80/20 split, no official split file found)")

    records = []  # metadata rows
    label_counts = {"train": {c: 0 for c in RESP_CLASSES}, "test": {c: 0 for c in RESP_CLASSES}}

    for split in ("train", "test"):
        (OUT_DIR / "respiratory" / split).mkdir(parents=True, exist_ok=True)

    idx = 0
    for wav_path in wav_files:
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            print(f"[ICBHI] WARNING: missing annotation for {wav_path.name}, skipping")
            continue

        pid = patient_id_from_filename(wav_path.stem)
        split = "train" if pid in train_patients else "test"

        cycles = parse_icbhi_annotation(txt_path)
        y_full = load_audio(wav_path)

        for cyc_i, (start, end, crackle, wheeze) in enumerate(cycles):
            s_samp = int(start * SR)
            e_samp = int(end * SR)
            y_cycle = y_full[s_samp:e_samp]
            if len(y_cycle) == 0:
                continue
            if band_limit_train and split == "train":
                y_cycle = low_pass_filter(y_cycle)
            logmel = preprocess_clip(y_cycle)
            label = cycle_label(crackle, wheeze)

            fname = f"{idx:06d}.npy"
            np.save(OUT_DIR / "respiratory" / split / fname, logmel)
            records.append({
                "index": idx,
                "filepath": f"respiratory/{split}/{fname}",
                "label": label,
                "label_id": RESP_CLASSES.index(label),
                "dataset": "ICBHI2017",
                "source_file": wav_path.name,
                "patient_id": pid,
                "cycle_index": cyc_i,
                "cycle_start_s": start,
                "cycle_end_s": end,
                "split": split,
            })
            label_counts[split][label] += 1
            idx += 1

    meta_path = OUT_DIR / "respiratory" / "metadata.csv"
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"[ICBHI] wrote {len(records)} cycles -> {meta_path}")
    for split in ("train", "test"):
        print(f"[ICBHI] {split} label counts: {label_counts[split]}")

    return records, label_counts


# ---------------------------------------------------------------------------
# CinC 2016 cardiac windowing
# ---------------------------------------------------------------------------
def load_reference(subdb_dir):
    ref = {}
    ref_path = subdb_dir / "REFERENCE.csv"
    with open(ref_path) as f:
        for row in csv.reader(f):
            if not row:
                continue
            fname, label = row[0], int(row[1])
            ref[fname] = "abnormal" if label == 1 else "normal"
    return ref


def window_recording(y, n_samples=N_SAMPLES, min_fraction=0.5):
    """Split a recording into consecutive non-overlapping n_samples windows.
    A trailing partial window is kept (zero-padded) only if it is at least
    min_fraction of the full window, otherwise it's dropped."""
    windows = []
    n = len(y)
    start = 0
    while start < n:
        end = start + n_samples
        chunk = y[start:end]
        if len(chunk) < n_samples:
            if len(chunk) >= n_samples * min_fraction:
                chunk = np.pad(chunk, (0, n_samples - len(chunk)), mode="constant")
                windows.append(chunk)
            break
        windows.append(chunk)
        start = end
    return windows


def build_cardiac_dataset():
    subdirs = sorted([d for d in CINC_ROOT.glob("training-*") if d.is_dir()])
    print(f"[CinC2016] found sub-databases: {[d.name for d in subdirs]}")

    all_files = []  # (wav_path, label, subdb)
    for d in subdirs:
        ref = load_reference(d)
        for wav_path in sorted(d.glob("*.wav")):
            label = ref.get(wav_path.stem)
            if label is None:
                print(f"[CinC2016] WARNING: no label for {wav_path.name}, skipping")
                continue
            all_files.append((wav_path, label, d.name))

    print(f"[CinC2016] total labeled recordings: {len(all_files)}")

    # No official held-out labels available to us (validation set labels are
    # a separate release); do a stratified 80/20 split at the recording level
    # so every window from a recording stays in one split.
    rng = random.Random(SEED)
    by_label = {"normal": [], "abnormal": []}
    for item in all_files:
        by_label[item[1]].append(item)
    train_files, test_files = [], []
    for label, items in by_label.items():
        items = items[:]
        rng.shuffle(items)
        n_train = round(len(items) * 0.8)
        train_files.extend(items[:n_train])
        test_files.extend(items[n_train:])
    print(f"[CinC2016] recording-level 80/20 split: {len(train_files)} train / {len(test_files)} test")

    for split in ("train", "test"):
        (OUT_DIR / "cardiac" / split).mkdir(parents=True, exist_ok=True)

    records = []
    label_counts = {"train": {c: 0 for c in CARDIAC_CLASSES}, "test": {c: 0 for c in CARDIAC_CLASSES}}
    idx = 0

    for split, files in (("train", train_files), ("test", test_files)):
        for wav_path, label, subdb in files:
            y_full = load_audio(wav_path)
            windows = window_recording(y_full)
            for w_i, y_win in enumerate(windows):
                logmel = wav_to_logmel(y_win)  # already fixed-length from window_recording
                fname = f"{idx:06d}.npy"
                np.save(OUT_DIR / "cardiac" / split / fname, logmel)
                records.append({
                    "index": idx,
                    "filepath": f"cardiac/{split}/{fname}",
                    "label": label,
                    "label_id": CARDIAC_CLASSES.index(label),
                    "dataset": f"CinC2016/{subdb}",
                    "source_file": wav_path.name,
                    "window_index": w_i,
                    "split": split,
                })
                label_counts[split][label] += 1
                idx += 1

    meta_path = OUT_DIR / "cardiac" / "metadata.csv"
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"[CinC2016] wrote {len(records)} windows -> {meta_path}")
    for split in ("train", "test"):
        print(f"[CinC2016] {split} label counts: {label_counts[split]}")

    return records, label_counts


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------
def compute_class_weights(train_label_counts, classes):
    counts = np.array([train_label_counts[c] for c in classes], dtype=np.float64)
    n_samples = counts.sum()
    n_classes = len(classes)
    weights = n_samples / (n_classes * np.maximum(counts, 1))
    return {c: float(w) for c, w in zip(classes, weights)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--band_limit_train", action="store_true",
                         help="low-pass ICBHI TRAIN cycles to HF_LUNG_BANDLIMIT_HZ (test untouched) "
                              "-- use when combining with HF_Lung_V1 via preprocess_hf_lung.py")
    args = parser.parse_args()

    run_utils.start_run(REPO_ROOT / "logs", "preprocess")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Building respiratory (ICBHI 2017) dataset")
    if args.band_limit_train:
        print(f"(TRAIN cycles band-limited to {HF_LUNG_BANDLIMIT_HZ}Hz to match HF_Lung_V1)")
    print("=" * 70)
    _, resp_counts = build_respiratory_dataset(band_limit_train=args.band_limit_train)

    print()
    print("=" * 70)
    print("Building cardiac (CinC 2016) dataset")
    print("=" * 70)
    _, cardiac_counts = build_cardiac_dataset()

    resp_weights = compute_class_weights(resp_counts["train"], RESP_CLASSES)
    cardiac_weights = compute_class_weights(cardiac_counts["train"], CARDIAC_CLASSES)

    print()
    print("=" * 70)
    print("Class weights (computed on train split only)")
    print("=" * 70)
    print("Respiratory:", resp_weights)
    print("Cardiac:", cardiac_weights)

    with open(OUT_DIR / "class_weights.json", "w") as f:
        json.dump({"respiratory": resp_weights, "cardiac": cardiac_weights}, f, indent=2)

    with open(OUT_DIR / "preprocess_config.json", "w") as f:
        json.dump({
            "sr": SR, "n_mels": N_MELS, "n_fft": N_FFT, "hop": HOP,
            "duration_s": DURATION_S, "n_samples": N_SAMPLES, "n_frames": N_FRAMES,
            "resp_classes": RESP_CLASSES, "cardiac_classes": CARDIAC_CLASSES,
            "seed": SEED,
        }, f, indent=2)

    print(f"\nDone. Output shape per sample: ({N_MELS}, {N_FRAMES})")


if __name__ == "__main__":
    main()
