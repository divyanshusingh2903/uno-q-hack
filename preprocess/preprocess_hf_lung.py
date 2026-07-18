"""
Fold the HF_Lung_V1 database (CC BY 4.0, Heroic-Faith Medical Science /
TSECC -- see data/raw/HF_Lung_V1/README.md) into the respiratory training
set as extra real (non-synthetic) data, to help close the SOTA gap
discussed in this project's research: at 9,765 recordings from 279
patients it is larger than ICBHI's 6,898 cycles from 126 patients.

Both HF_Lung_V1's `train` and `test` folders are folded into OUR train
split only -- never our test split -- so the existing ICBHI-derived test
set stays the sole, uncontaminated evaluation truth and every Score we've
already reported stays comparable.

HF_Lung_V1 doesn't have ICBHI-style breath-cycle annotations (no single
start/end per full inhale+exhale cycle) -- it has independent event-level
labels instead:
    I               inhalation
    E               exhalation
    D               discontinuous adventitious sound (their label for
                     what ICBHI calls "crackle" -- confirmed via the
                     dataset's own README: "discontinuous adventitious
                     sound (all are crackles)")
    Wheeze/Rhonchi/Stridor   continuous adventitious sounds

Pseudo-cycles are derived as [start of inhalation i, start of inhalation
i+1) (last cycle in a recording runs to the 15s clip end), which is the
same "one full breath" framing ICBHI's own cycles represent, just recovered
from event timestamps instead of being labeled directly. Wheeze/Rhonchi/
Stridor are all folded into ICBHI's single "wheeze" bucket -- a real,
acknowledged simplification (ICBHI doesn't distinguish rhonchi/stridor from
wheeze), not a claim that they're acoustically identical.

Important caveat this script does NOT solve: HF_Lung_V1 was recorded at
4kHz vs ICBHI's 16kHz. Audio here is upsampled to 16kHz for pipeline
compatibility, but that's pure interpolation -- it does not recover real
energy above the original ~2kHz Nyquist limit. A classifier trained on the
pooled data could learn "silence above 2kHz" as a spurious dataset-identity
shortcut instead of real acoustic features. Worth watching for in results;
not addressed here (would need band-limiting ICBHI to match, or keeping
HF_Lung_V1 in a separate pretraining stage rather than pooling directly).

Usage:
    python preprocess/preprocess_hf_lung.py
"""
import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

HF_LUNG_DIR = REPO_ROOT / "data" / "raw" / "HF_Lung_V1"
RESP_DIR = REPO_ROOT / "data" / "processed" / "respiratory"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

WHEEZE_FAMILY = {"Wheeze", "Rhonchi", "Stridor"}
CRACKLE_TOKEN = "D"
INHALE_TOKEN = "I"


def parse_label_file(path):
    """Return list of (event_type, start_s, end_s)."""
    events = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            ev, start_str, end_str = parts
            events.append((ev, _hms_to_seconds(start_str), _hms_to_seconds(end_str)))
    return events


def _hms_to_seconds(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def patient_id_from_filename(stem):
    """'same date == likely same subject' per the dataset's own README --
    used only for bookkeeping (both folders go to our train split anyway,
    so there's no split-leakage decision riding on this)."""
    if stem.startswith("steth_"):
        parts = stem.split("_")
        return parts[1] if len(parts) > 1 else stem
    if stem.startswith("trunc_"):
        m = re.match(r"trunc_(\d{4}-\d{2}-\d{2})", stem)
        return m.group(1) if m else stem
    return stem


def cycles_from_events(events, recording_duration_s=15.0):
    """Pseudo-cycles: [start of inhalation i, start of inhalation i+1),
    last cycle runs to end of recording. Returns list of (start, end,
    crackle_flag, wheeze_flag)."""
    inhale_starts = sorted(s for ev, s, e in events if ev == INHALE_TOKEN)
    if not inhale_starts:
        return []
    bounds = inhale_starts + [recording_duration_s]

    def overlaps(a_start, a_end, b_start, b_end):
        return a_start < b_end and a_end > b_start

    cycles = []
    for i in range(len(inhale_starts)):
        c_start, c_end = bounds[i], bounds[i + 1]
        if c_end <= c_start:
            continue
        crackle = any(ev == CRACKLE_TOKEN and overlaps(c_start, c_end, s, e) for ev, s, e in events)
        wheeze = any(ev in WHEEZE_FAMILY and overlaps(c_start, c_end, s, e) for ev, s, e in events)
        cycles.append((c_start, c_end, crackle, wheeze))
    return cycles


def cycle_label(crackle, wheeze):
    if crackle and wheeze:
        return "both"
    if crackle:
        return "crackle"
    if wheeze:
        return "wheeze"
    return "normal"


def build_hf_lung_cycles():
    wav_files = sorted(HF_LUNG_DIR.glob("*/*.wav"))
    print(f"[HF_Lung_V1] found {len(wav_files)} recordings across train/+test/ (both folded into OUR train split)")

    records = []
    label_counts = {c: 0 for c in pp.RESP_CLASSES}
    skipped_no_inhale = 0

    for wav_path in wav_files:
        label_path = wav_path.with_name(wav_path.stem + "_label.txt")
        if not label_path.exists():
            continue
        events = parse_label_file(label_path)
        cycles = cycles_from_events(events)
        if not cycles:
            skipped_no_inhale += 1
            continue

        y_full = librosa.load(str(wav_path), sr=pp.SR, mono=True)[0].astype(np.float32)
        pid = patient_id_from_filename(wav_path.stem)

        for cyc_i, (start, end, crackle, wheeze) in enumerate(cycles):
            s_samp, e_samp = int(start * pp.SR), int(end * pp.SR)
            y_cycle = y_full[s_samp:e_samp]
            if len(y_cycle) == 0:
                continue
            logmel = pp.preprocess_clip(y_cycle)
            label = cycle_label(crackle, wheeze)

            records.append({
                "filepath": None,  # filled in once we know the global index
                "logmel": logmel,
                "label": label,
                "label_id": pp.RESP_CLASSES.index(label),
                "dataset": "HF_Lung_V1",
                "source_file": wav_path.name,
                "patient_id": pid,
                "cycle_index": cyc_i,
                "cycle_start_s": start,
                "cycle_end_s": end,
                "split": "train",
            })
            label_counts[label] += 1

    print(f"[HF_Lung_V1] {skipped_no_inhale} recordings skipped (no inhalation events labeled)")
    print(f"[HF_Lung_V1] derived {len(records)} pseudo-cycles, label counts: {label_counts}")
    return records


def subsample_stratified(records, max_cycles, seed=42):
    """Cap the number of HF_Lung_V1 cycles added, sampled proportionally
    per class (not just the first N) so the label mix is preserved.
    Without this, HF_Lung_V1's ~34K cycles would outnumber ICBHI's ~10K
    train cycles ~3:1 and dominate the gradient -- the first combined run
    showed this hurts more than it helps (teacher Score 0.573 -> 0.298)."""
    if max_cycles is None or len(records) <= max_cycles:
        return records
    rng = np.random.RandomState(seed)
    by_label = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)
    kept = []
    for label, group in by_label.items():
        n_keep = round(max_cycles * len(group) / len(records))
        idx = rng.choice(len(group), size=min(n_keep, len(group)), replace=False)
        kept.extend(group[i] for i in idx)
    rng.shuffle(kept)
    return kept


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_cycles", type=int, default=10000,
                         help="cap on HF_Lung_V1 cycles added, stratified by label (default 10000, "
                              "roughly matching ICBHI's own ~10K augmented train cycles so it doesn't "
                              "dominate the combined train set). Pass 0 for no cap.")
    args = parser.parse_args()
    max_cycles = None if args.max_cycles == 0 else args.max_cycles

    run_utils.start_run(REPO_ROOT / "logs", "preprocess_hf_lung")

    if not HF_LUNG_DIR.exists():
        print(f"ERROR: {HF_LUNG_DIR} not found. Clone/extract HF_Lung_V1 there first.")
        sys.exit(1)
    if not (RESP_DIR / "metadata.csv").exists():
        print("ERROR: data/processed/respiratory/metadata.csv not found. Run preprocess/preprocess.py first.")
        sys.exit(1)

    records = build_hf_lung_cycles()
    if not records:
        print("No cycles derived, nothing to add.")
        return

    records = subsample_stratified(records, max_cycles)
    print(f"After stratified subsampling (cap={max_cycles}): {len(records)} cycles")

    meta = pd.read_csv(RESP_DIR / "metadata.csv")
    next_idx = int(meta["index"].max()) + 1

    (RESP_DIR / "train").mkdir(parents=True, exist_ok=True)
    new_rows = []
    for i, rec in enumerate(records):
        idx = next_idx + i
        fname = f"{idx:06d}.npy"
        np.save(RESP_DIR / "train" / fname, rec.pop("logmel"))
        rec["index"] = idx
        rec["filepath"] = f"respiratory/train/{fname}"
        new_rows.append(rec)

    new_df = pd.DataFrame(new_rows)[list(meta.columns)]
    combined = pd.concat([meta, new_df], ignore_index=True)
    combined.to_csv(RESP_DIR / "metadata.csv", index=False)
    print(f"\nAdded {len(new_rows)} HF_Lung_V1 train cycles -> {RESP_DIR / 'metadata.csv'}")

    new_train = combined[combined.split == "train"]
    print(f"New respiratory train label counts (ICBHI + HF_Lung_V1, before augment_respiratory.py):")
    print(new_train.groupby("label").size())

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
    print("\nNote: run train/augment_respiratory.py AFTER this script if you still want synthetic "
          "augmentation on top -- it's ICBHI-only (guarded by dataset==\"ICBHI2017\") and will "
          "recompute class weights again over the enlarged pool.")


if __name__ == "__main__":
    main()
