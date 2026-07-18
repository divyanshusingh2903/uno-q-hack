"""
Rebuild fixed-length 16kHz raw waveforms for every respiratory cycle already
listed in data/processed/respiratory/metadata.csv, so YAMNet (which consumes
raw waveform, not log-mel) can be run over the exact same cycles/split used
everywhere else. Reuses metadata's source_file/cycle_start_s/cycle_end_s
rather than re-deriving the cycle split, so array index i here lines up
1:1 with metadata row i (same idx, same split) -- this alignment is what
lets train_resp_teacher_yamnet.py's cached soft labels be joined back to
the student's training arrays later.

Dataset-aware: ICBHI2017 rows load from pp.ICBHI_DIR; HF_Lung_V1 rows (added
by preprocess_hf_lung.py) load from data/raw/HF_Lung_V1/{train,test}/ instead
-- HF_Lung_V1's own train/test subfolder isn't stored in metadata.csv's
source_file, so both are tried (filenames are timestamp-unique, no collisions
in practice) and pp.load_audio(..., sr=pp.SR) upsamples HF_Lung_V1's native
4kHz to match (see preprocess_hf_lung.py's docstring for the bandwidth
caveat this doesn't solve).

Usage:
    python train/extract_resp_waveforms.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
import preprocess as pp  # noqa: E402
import run_utils  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = PROCESSED_DIR / "respiratory_wav"
HF_LUNG_DIR = REPO_ROOT / "data" / "raw" / "HF_Lung_V1"


def resolve_source_path(dataset, source_file):
    if dataset == "ICBHI2017":
        return pp.ICBHI_DIR / source_file
    if dataset == "HF_Lung_V1":
        for sub in ("train", "test"):
            candidate = HF_LUNG_DIR / sub / source_file
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"{source_file} not found under {HF_LUNG_DIR}/{{train,test}}")
    raise ValueError(f"Unknown dataset {dataset!r} for source_file {source_file!r}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--band_limit_train", action="store_true",
                         help="must match preprocess.py's --band_limit_train flag -- low-pass ICBHI "
                              "TRAIN cycles (never test) to match HF_Lung_V1's bandwidth")
    args = parser.parse_args()

    run_utils.start_run(REPO_ROOT / "logs", "extract_resp_waveforms")
    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    for split in ("train", "test"):
        (OUT_DIR / split).mkdir(parents=True, exist_ok=True)

    # metadata.csv rows are grouped by (dataset, source_file) (each dataset's
    # ingestion script writes one wav file's cycles consecutively), so a
    # single last-loaded-file cache avoids re-reading the same wav for every
    # cycle within it.
    cur_key, cur_audio = None, None
    for i, row in meta.iterrows():
        out_path = OUT_DIR / row.split / f"{row['index']:06d}.npy"
        if out_path.exists():
            continue
        key = (row.dataset, row.source_file)
        if key != cur_key:
            cur_key = key
            cur_audio = pp.load_audio(resolve_source_path(row.dataset, row.source_file))
        y_full = cur_audio
        s_samp = int(row.cycle_start_s * pp.SR)
        e_samp = int(row.cycle_end_s * pp.SR)
        y_cycle = y_full[s_samp:e_samp]
        if args.band_limit_train and row.dataset == "ICBHI2017" and row.split == "train":
            y_cycle = pp.low_pass_filter(y_cycle)
        y_fixed = pp.pad_or_crop(y_cycle, pp.N_SAMPLES)
        np.save(out_path, y_fixed.astype(np.float32))

        if i % 1000 == 0:
            print(f"{i}/{len(meta)} cycles done")

    print(f"Done. Waveforms written to {OUT_DIR}")


if __name__ == "__main__":
    main()
