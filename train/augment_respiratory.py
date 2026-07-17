"""
Offline raw-audio-domain augmentation for the respiratory train split only
(the underperforming head). Adds real pitch-shifted / time-stretched /
gain-scaled / noise-injected copies -- not the crude spectrogram-domain
roll/jitter used for on-the-fly augmentation -- following the recipe
reported in ICBHI augmentation literature: pitch shift +/-2 semitones,
time-stretch 0.9-1.1x, noise at ~10dB SNR, plus random amplitude/gain
scaling to simulate the contact-pressure/mic-gain variation across ICBHI's
four recording devices.

Copies are weighted per class (more copies for rarer classes) so this also
directly reduces the train-set class imbalance, on top of adding augmented
diversity. This also shrinks the disparity between how many times the
respiratory vs cardiac datasets get revisited per epoch (see train.py) by
growing the smaller dataset instead of just re-weighting it.

Only touches the train split -- test split is left untouched so evaluation
stays on genuine held-out data.

Runs the actual audio augmentation (pitch shift + time stretch are slow,
~0.7s per copy) across a process pool since ~4000+ copies would take ~50min
serially.

Usage:
    python train/augment_respiratory.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
sys.path.insert(0, str(REPO_ROOT / "train"))
import preprocess as pp  # noqa: E402
from audio_augment_utils import add_noise_at_snr, apply_gain  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESP_DIR = PROCESSED_DIR / "respiratory"

SEED = 123
# extra augmented copies per original train sample, by class -- rarer
# classes get more copies, which both diversifies and rebalances
COPIES_BY_CLASS = {"normal": 0, "crackle": 1, "wheeze": 3, "both": 6}
N_WORKERS = 14
GAIN_DB_RANGE = (-6.0, 6.0)


def augment_once(y, sr, rng):
    n_steps = rng.uniform(-2, 2)
    rate = rng.uniform(0.9, 1.1)
    y_aug = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    y_aug = librosa.effects.time_stretch(y_aug, rate=rate)
    y_aug = apply_gain(y_aug, GAIN_DB_RANGE, rng)
    y_aug = add_noise_at_snr(y_aug, snr_db=10.0, rng=rng)
    return pp.pad_or_crop(y_aug, pp.N_SAMPLES)


def _process_row_job(job):
    """Runs in a worker process: generate every augmented copy for one
    original row, save each directly to disk, and return the (cheap, small)
    metadata rows -- avoids shipping big float32 arrays back through IPC."""
    row, indices, seed = job
    y_full = pp.load_audio(pp.ICBHI_DIR / row["source_file"])
    s, e = int(row["cycle_start_s"] * pp.SR), int(row["cycle_end_s"] * pp.SR)
    y_orig = y_full[s:e]
    if len(y_orig) == 0:
        return []

    rng = np.random.default_rng(seed)
    new_rows = []
    for idx in indices:
        y_aug = augment_once(y_orig, pp.SR, rng)
        logmel = pp.wav_to_logmel(y_aug)
        fname = f"{idx:06d}.npy"
        np.save(RESP_DIR / "train" / fname, logmel)
        new_rows.append({
            "index": idx,
            "filepath": f"respiratory/train/{fname}",
            "label": row["label"],
            "label_id": row["label_id"],
            "dataset": row["dataset"],
            "source_file": row["source_file"],
            "patient_id": row["patient_id"],
            "cycle_index": row["cycle_index"],
            "cycle_start_s": row["cycle_start_s"],
            "cycle_end_s": row["cycle_end_s"],
            "split": "train",
        })
    return new_rows


def main():
    run_utils.start_run(REPO_ROOT / "logs", "augment_respiratory")
    meta = pd.read_csv(RESP_DIR / "metadata.csv")
    train_meta = meta[meta.split == "train"].reset_index(drop=True)
    next_idx = int(meta["index"].max()) + 1

    print(f"Original respiratory train label counts:\n{train_meta.groupby('label').size()}")

    jobs = []
    for i, row in train_meta.iterrows():
        n_copies = COPIES_BY_CLASS[row["label"]]
        if n_copies == 0:
            continue
        indices = list(range(next_idx, next_idx + n_copies))
        next_idx += n_copies
        jobs.append((row.to_dict(), indices, SEED + i))

    total_copies = sum(len(j[1]) for j in jobs)
    print(f"Dispatching {len(jobs)} rows -> {total_copies} augmented copies across {N_WORKERS} workers...")

    new_rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = [ex.submit(_process_row_job, job) for job in jobs]
        done = 0
        for fut in as_completed(futures):
            new_rows.extend(fut.result())
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)} rows done")

    if not new_rows:
        print("No augmented copies generated (COPIES_BY_CLASS all zero?)")
        return

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([meta, new_df], ignore_index=True)
    combined.to_csv(RESP_DIR / "metadata.csv", index=False)
    print(f"\nAdded {len(new_rows)} augmented respiratory train samples.")

    new_train = combined[combined.split == "train"]
    print(f"New respiratory train label counts:\n{new_train.groupby('label').size()}")

    # recompute respiratory class weights on the enlarged, more balanced train set
    counts = new_train.groupby("label").size()
    n_samples = counts.sum()
    n_classes = len(pp.RESP_CLASSES)
    resp_weights = {
        c: float(n_samples / (n_classes * max(counts.get(c, 1), 1)))
        for c in pp.RESP_CLASSES
    }
    with open(PROCESSED_DIR / "class_weights.json") as f:
        all_weights = json.load(f)
    all_weights["respiratory"] = resp_weights
    with open(PROCESSED_DIR / "class_weights.json", "w") as f:
        json.dump(all_weights, f, indent=2)
    print(f"\nUpdated respiratory class weights: {resp_weights}")


if __name__ == "__main__":
    main()
