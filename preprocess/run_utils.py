"""
Shared run-directory helper for preprocess/ and train/ scripts.

Every invocation of a pipeline script gets its own logs/<prefix>_<id>/
folder (id = 6 random lowercase-alnum chars) instead of writing flat files
into logs/ -- the previous approach required hand-appended suffixes
(train_history_run2_focal.json, training_curves_run1_baseline.png, ...) to
avoid each run overwriting the last, which is what made logs/ unreadable.

stdout/stderr are tee'd into <prefix>.log inside that run dir, so a plain
`python train/train.py` captures the same log a manual
`| tee logs/train.log` used to -- no shell redirection needed.

Scripts that consume another script's output (plot_history.py reading
train.py's history, distill_resp_student.py reading the YAMNet teacher's
soft labels) locate it via find_latest_run_dir() rather than a fixed path.
"""
import random
import string
import sys
from pathlib import Path


def _random_id(k=6):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=k))


def make_run_dir(logs_root, prefix):
    """Create and return a fresh logs/<prefix>_<random_id>/ directory."""
    logs_root = Path(logs_root)
    logs_root.mkdir(exist_ok=True)
    while True:
        run_dir = logs_root / f"{prefix}_{_random_id()}"
        try:
            run_dir.mkdir(parents=True)
            return run_dir
        except FileExistsError:
            continue  # id collision (astronomically unlikely) -- just retry


def find_latest_run_dir(logs_root, prefix):
    """Return the most recently created logs/<prefix>_*/ dir, or None if
    no run of that kind has happened yet."""
    logs_root = Path(logs_root)
    candidates = sorted(logs_root.glob(f"{prefix}_*"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def start_run(logs_root, prefix):
    """Create a fresh run dir and tee stdout+stderr into <prefix>.log
    inside it. Call once at the top of main(). Returns the run dir Path --
    use it in place of a fixed LOGS_DIR for anything this run writes."""
    run_dir = make_run_dir(logs_root, prefix)
    log_file = open(run_dir / f"{prefix}.log", "w")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print(f"Run directory: {run_dir}")
    return run_dir
