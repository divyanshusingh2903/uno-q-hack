"""
Rebuild fixed-length 16kHz raw waveforms for every respiratory cycle already
listed in data/processed/respiratory/metadata.csv, so YAMNet (which consumes
raw waveform, not log-mel) can be run over the exact same cycles/split used
everywhere else. Reuses metadata's source_file/cycle_start_s/cycle_end_s
rather than re-deriving the cycle split, so array index i here lines up
1:1 with metadata row i (same idx, same split) -- this alignment is what
lets train_resp_teacher_yamnet.py's cached soft labels be joined back to
the student's training arrays later.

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


def main():
    run_utils.start_run(REPO_ROOT / "logs", "extract_resp_waveforms")
    meta = pd.read_csv(PROCESSED_DIR / "respiratory" / "metadata.csv")
    for split in ("train", "test"):
        (OUT_DIR / split).mkdir(parents=True, exist_ok=True)

    # metadata.csv rows are grouped by source_file (built one wav file at a
    # time), so a single last-loaded-file cache avoids re-reading the same
    # wav for every cycle within it.
    cur_file, cur_audio = None, None
    for i, row in meta.iterrows():
        out_path = OUT_DIR / row.split / f"{row['index']:06d}.npy"
        if out_path.exists():
            continue
        if row.source_file != cur_file:
            cur_file = row.source_file
            cur_audio = pp.load_audio(pp.ICBHI_DIR / cur_file)
        y_full = cur_audio
        s_samp = int(row.cycle_start_s * pp.SR)
        e_samp = int(row.cycle_end_s * pp.SR)
        y_cycle = y_full[s_samp:e_samp]
        y_fixed = pp.pad_or_crop(y_cycle, pp.N_SAMPLES)
        np.save(out_path, y_fixed.astype(np.float32))

        if i % 1000 == 0:
            print(f"{i}/{len(meta)} cycles done")

    print(f"Done. Waveforms written to {OUT_DIR}")


if __name__ == "__main__":
    main()
