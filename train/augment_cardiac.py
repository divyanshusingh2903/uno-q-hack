"""
Offline raw-audio-domain augmentation for the cardiac train split only.
Unlike augment_respiratory.py, this skips pitch-shift/time-stretch --
heart sounds don't vary in pitch the way lung sounds with wheezes do, and
timing (S1/S2 spacing) is diagnostically meaningful, so stretching it is a
worse idea here. Uses only random amplitude/gain scaling + noise injection,
both of which are cheap (no librosa.effects phase vocoder), so this runs
serially fast enough without a process pool.

Targets the minority "abnormal" class to reduce the train-set imbalance
(currently normal=11230, abnormal=3438, ~3.27x) alongside adding real
amplitude/noise diversity that the on-the-fly spectrogram-domain jitter in
train.py doesn't capture.

Only touches the train split -- test split is left untouched.

Usage:
    python train/augment_cardiac.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
sys.path.insert(0, str(REPO_ROOT / "train"))
import preprocess as pp  # noqa: E402
from audio_augment_utils import add_noise_at_snr, apply_gain  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CARDIAC_DIR = PROCESSED_DIR / "cardiac"

SEED = 456
# extra augmented copies per original train sample, by class
COPIES_BY_CLASS = {"normal": 0, "abnormal": 3}
GAIN_DB_RANGE = (-6.0, 6.0)


def augment_once(y, rng):
    y_aug = apply_gain(y, GAIN_DB_RANGE, rng)
    y_aug = add_noise_at_snr(y_aug, snr_db=10.0, rng=rng)
    return y_aug


def main():
    run_utils.start_run(REPO_ROOT / "logs", "augment_cardiac")
    meta = pd.read_csv(CARDIAC_DIR / "metadata.csv")
    train_meta = meta[meta.split == "train"].reset_index(drop=True)
    next_idx = int(meta["index"].max()) + 1

    print(f"Original cardiac train label counts:\n{train_meta.groupby('label').size()}")

    rng = np.random.default_rng(SEED)
    new_rows = []
    audio_cache = {}  # (source_file, subdb) -> windows list

    to_augment = train_meta[train_meta.label.map(lambda c: COPIES_BY_CLASS[c] > 0)]
    print(f"Augmenting {len(to_augment)} rows...")

    for i, row in to_augment.iterrows():
        n_copies = COPIES_BY_CLASS[row.label]
        cache_key = row.source_file
        if cache_key not in audio_cache:
            subdb = row.dataset.split("/")[1]
            y_full = pp.load_audio(pp.CINC_ROOT / subdb / row.source_file)
            audio_cache[cache_key] = pp.window_recording(y_full)
        windows = audio_cache[cache_key]
        y_orig = windows[int(row.window_index)]

        for _ in range(n_copies):
            y_aug = augment_once(y_orig, rng)
            logmel = pp.wav_to_logmel(y_aug)
            fname = f"{next_idx:06d}.npy"
            np.save(CARDIAC_DIR / "train" / fname, logmel)
            new_rows.append({
                "index": next_idx,
                "filepath": f"cardiac/train/{fname}",
                "label": row.label,
                "label_id": row.label_id,
                "dataset": row.dataset,
                "source_file": row.source_file,
                "window_index": row.window_index,
                "split": "train",
            })
            next_idx += 1

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(train_meta)} rows scanned, {len(new_rows)} copies so far")

    if not new_rows:
        print("No augmented copies generated (COPIES_BY_CLASS all zero?)")
        return

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([meta, new_df], ignore_index=True)
    combined.to_csv(CARDIAC_DIR / "metadata.csv", index=False)
    print(f"\nAdded {len(new_rows)} augmented cardiac train samples.")

    new_train = combined[combined.split == "train"]
    print(f"New cardiac train label counts:\n{new_train.groupby('label').size()}")

    counts = new_train.groupby("label").size()
    n_samples = counts.sum()
    n_classes = len(pp.CARDIAC_CLASSES)
    cardiac_weights = {
        c: float(n_samples / (n_classes * max(counts.get(c, 1), 1)))
        for c in pp.CARDIAC_CLASSES
    }
    with open(PROCESSED_DIR / "class_weights.json") as f:
        all_weights = json.load(f)
    all_weights["cardiac"] = cardiac_weights
    with open(PROCESSED_DIR / "class_weights.json", "w") as f:
        json.dump(all_weights, f, indent=2)
    print(f"\nUpdated cardiac class weights: {cardiac_weights}")


if __name__ == "__main__":
    main()
