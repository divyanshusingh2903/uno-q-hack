# Stethoscope Sound Classifier

Two-task audio classifier for a hackathon, targeting the Arduino Uno Q (Qualcomm QRB2210, quad-core Cortex-A53):
- **Respiratory**: normal / crackle / wheeze / both (ICBHI 2017 dataset)
- **Cardiac**: normal / abnormal (PhysioNet/CinC 2016 dataset)

Shared MobileNet-style depthwise-separable backbone (~81K params) with two classification heads, trained on log-mel spectrograms, exported to int8 TFLite for on-device inference.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Raw data expected at `data/raw/ICBHI_final_database` and `data/raw/physionet.org` (see build instructions for dataset details).

`requirements.txt` installs plain CPU `tensorflow` (see "Why CPU, not GPU" below for why that's the recommended path for this model). If you want to experiment with GPU anyway, additionally run `pip install "tensorflow[and-cuda]"` to pull in the CUDA/cuDNN libs.

## Why CPU, not GPU

This machine has an RTX 3050 Laptop GPU (4GB VRAM), and training was benchmarked on both. **CPU won decisively for this specific model** — not because GPU setup was broken, but because the model is too small to benefit from a discrete GPU:

| Config | Time per epoch | 25 epochs |
|---|---|---|
| CPU, batch=32 | ~106s | ~44 min |
| GPU, batch=32, no XLA | ~482s | ~200 min |
| GPU, batch=128, XLA + mixed_fp16 + GPU-prefetch (fully tuned) | ~237s | ~99 min |

GPU also paid a one-time XLA compilation tax of **~5 minutes** before any training happened at all, on top of the per-epoch cost above.

Why: at ~81K params with small per-layer tensors (64×401 input, shrunk through stride-2 depthwise-separable convs), each training step is dominated by kernel-launch and host↔device transfer overhead rather than actual compute. `nvidia-smi` showed the GPU pinned at 98-100% "utilization" but stuck in the **P8** (low-power) performance state, drawing ~12W of its 30W cap — a textbook sign of a workload that's launch-overhead-bound, not compute-bound. Mixed precision, larger batches, XLA fusion, and GPU-side prefetching were all tried and none closed the gap. CPU has no host↔device transfer tax at all for a model this size, so it wins outright.

If you want to force GPU anyway (e.g. training a much larger model later), it's used automatically by `train.py`/`smoke_test.py` whenever visible — no flag needed. To force CPU explicitly:

```bash
CUDA_VISIBLE_DEVICES=-1 python train/train.py
```

`LD_LIBRARY_PATH` for the pip-installed CUDA/cuDNN libs (`tensorflow[and-cuda]`) is already baked into `.venv/bin/activate`, so GPU detection works out of the box when you do want it.

## Commands

Run in order from the repo root, with the venv activated:

```bash
source .venv/bin/activate

# 1. Preprocess both datasets into fixed-shape log-mel spectrograms (~10-15 min)
python preprocess/preprocess.py

# 2. Grow + rebalance the respiratory train set with real audio-domain
#    augmentation (pitch shift, time-stretch, gain, noise) -- only needed
#    once, only touches data/processed/respiratory/train (~4-5 min, parallelized)
python train/augment_respiratory.py

# 3. Same idea for cardiac's minority "abnormal" class (gain + noise only --
#    no pitch/time-stretch, since heart sound timing is diagnostic) (~2-3 min)
python train/augment_cardiac.py

# 4. Sanity-check the model architecture (shapes, param count)
python train/model.py

# 5. Quick end-to-end smoke test before committing to a full run (~1-2 min)
python train/smoke_test.py

# 6. Full training run (~46 min on CPU)
python train/train.py

# 7. Export to TFLite (float + int8 quantized) and compare accuracy
python train/export_tflite.py

# 8. Build sanity_check/ folder (known clips + expected outputs) for on-device verification
python train/make_sanity_check.py
```

Every run of a preprocess/ or train/ script creates its own
`logs/<script_name>_<random_id>/` folder (e.g. `logs/train_a3f9k2/`) and tees
its console output into `<script_name>.log` inside it, alongside whatever
structured output that script produces (`train_history.json`,
`quantization_comparison.json`, etc.) -- no more manual `| tee` or
hand-appended suffixes to avoid one run overwriting the last. Scripts that
depend on a previous script's output (`plot_history.py` on `train.py`,
`distill_resp_student.py` on `train_resp_teacher_yamnet.py`) automatically
use the most recently created matching run folder.

## Two-model deployment: respiratory and cardiac are now trained separately

The shared multi-task model's respiratory Score (0.4915, RESULTS.md) was barely
above the "always predict normal" floor (~0.50). An ablation
(`train/ablation_resp_only.py`) ruled out negative transfer from the shared
cardiac backbone as the cause (a respiratory-only model scored the same,
0.4977) -- the bottleneck was the respiratory task/recipe itself, not the
shared architecture. Since cardiac's shared-model result was already
near-SOTA (~0.87, matching the official 2016 challenge winner) and doesn't
need touching, and respiratory needed a fundamentally different recipe
anyway, the two heads are now trained as two independent models with no
shared backbone:

```bash
# Cardiac: standalone script, same recipe as train.py's cardiac path
# (unchanged hyperparameters/augmentation -- this is a refactor, not a
# retrain-with-different-settings), just without the respiratory
# entanglement. ~25-30 min.
python train/train_cardiac_only.py

# Respiratory pipeline:
# 0. (One-time) Clone HF_Lung_V1 (CC BY 4.0, 9,765 recordings from 279
#    patients -- larger than ICBHI's own 6,898 cycles/126 patients) into
#    data/raw/HF_Lung_V1/, then fold it into the respiratory train split
#    as real (non-synthetic) extra data. HF_Lung_V1 has no ICBHI-style
#    cycle annotations, so preprocess_hf_lung.py derives pseudo-cycles from
#    consecutive inhalation events -- see its docstring for the exact
#    labeling logic and the 4kHz-vs-16kHz sample-rate caveat it does NOT
#    solve. Both of HF_Lung_V1's own train/test folders go into OUR train
#    split only, so the ICBHI-derived test set stays the sole eval truth.
git clone https://gitlab.com/techsupportHF/HF_Lung_V1.git /tmp/HF_Lung_V1
# extract train.7z.001-010 and test.7z.001-003 (7z multi-volume archives --
# `pip install py7zr` if you don't have a 7z CLI, see git history for the
# exact multivolumefile+py7zr extraction snippet used here) into
# data/raw/HF_Lung_V1/{train,test}/
python preprocess/preprocess_hf_lung.py

# 1. Rebuild raw 16kHz waveforms per respiratory cycle (YAMNet needs raw
#    audio, not log-mel; also upsamples HF_Lung_V1's native 4kHz)
python train/extract_resp_waveforms.py

# 2. Train a YAMNet-transfer-learning "teacher": frozen AudioSet-pretrained
#    backbone (1024-d mean-pooled embedding + max-pooled raw 521-way
#    AudioSet class scores -- AudioSet has literal "Wheeze"/"Crackle"
#    output classes) feeding a small trainable head. Never deployed, just
#    supplies soft labels for distillation. First run downloads YAMNet
#    (~15MB) from TF-Hub.
python train/train_resp_teacher_yamnet.py

# 3. Distill the teacher's soft labels into the small on-device model
#    (same 65K-param backbone as the ablation), combined with real
#    SpecAugment (train/spec_augment.py). This is the model that's
#    actually deployed for respiratory.
python train/distill_resp_student.py

# 4. Optional: per-class decision threshold tuning on top of a trained
#    respiratory model. In practice this has twice now found weights that
#    look good on its validation carve-out but don't generalize to test --
#    always check the "Delta vs plain argmax on test" line before trusting
#    the tuned weights over the plain model.
python train/tune_resp_thresholds.py --model models/stetho_resp_distilled_best.keras
```

Current best respiratory result: Score 0.4915 -> **0.522** (Se 0.099 -> 0.268,
Sp 0.884 -> 0.776) via steps 1-3, using the distilled model's plain argmax
output (not threshold-tuned). Still well below published ICBHI SOTA (~0.65-0.73)
-- next candidate improvement is a two-stage hierarchical classifier
(normal-vs-abnormal gate, then a second small classifier among abnormal
cycles only), which is what current SOTA methods do differently and hasn't
been tried here yet.

**Deployment note:** `models/stetho_cardiac_only_best.keras` (cardiac) and
`models/stetho_resp_distilled_best.keras` (respiratory) are two separate
models now -- there is no single unified checkpoint. `train.py`'s original
shared multi-task model is kept for reference/comparison but is no longer
the one to deploy.

## Layout

```
preprocess/preprocess.py       # shared preprocessing (also reusable on-device)
preprocess/preprocess_hf_lung.py  # folds HF_Lung_V1 into the respiratory train split (real extra data)
train/model.py                  # two-head model architecture
train/audio_augment_utils.py    # shared gain/noise augmentation primitives
train/augment_respiratory.py    # offline audio-domain augmentation for respiratory train set
train/augment_cardiac.py        # offline audio-domain augmentation for cardiac train set
train/train.py                  # original shared multi-task loop (focal loss) -- reference only, no longer deployed
train/train_cardiac_only.py     # standalone cardiac training -- same recipe as train.py's cardiac path, no shared backbone
train/extract_resp_waveforms.py # rebuilds raw 16kHz waveforms per respiratory cycle for YAMNet
train/train_resp_teacher_yamnet.py  # YAMNet-transfer-learning teacher (never deployed, supplies soft labels)
train/distill_resp_student.py   # distills the teacher into the deployed 65K-param respiratory model
train/spec_augment.py           # frequency/time masking used by distill_resp_student.py
train/tune_resp_thresholds.py   # optional per-class decision threshold search
train/ablation_resp_only.py     # the ablation that ruled out shared-backbone negative transfer
train/plot_history.py           # loss/Se/Sp/Score/accuracy curves -> training_curves.png in the latest train run folder
train/export_tflite.py          # TFLite export + int8 quantization + comparison
train/make_sanity_check.py      # builds sanity_check/ deliverable
train/smoke_test.py             # quick shape/pipeline check before full training
preprocess/run_utils.py         # per-run logs/<script>_<id>/ folder + stdout/stderr tee, shared by every script below
data/processed/                 # preprocessed .npy spectrograms + metadata.csv (gitignored, regenerate via steps 1-3)
models/                         # trained .keras and .tflite models (gitignored, regenerate via steps 6-7)
sanity_check/                    # known-good test clips + expected model outputs
logs/                            # one <script_name>_<random_id>/ subfolder per run -- log text, metrics json, plots
```

## Memory note

`train.py` caches the full train+test spectrogram arrays for both tasks in RAM for training speed (avoids a per-sample disk-read bottleneck). With the fully augmented datasets (~33K samples total) this is a few GB resident — comfortable on a machine with free headroom, but if you're low on RAM/swap from other running apps, `train/smoke_test.py` and `train/train.py` can get OOM-killed (exit code 137, no Python traceback). Free up memory (close other apps) before running, or check `free -h` if a run silently dies.

See [RESULTS.md](RESULTS.md) for dataset counts, final metrics, and quantization impact once training completes.

See [EXPERIMENTS.md](EXPERIMENTS.md) for the full log of respiratory improvement experiments (YAMNet distillation, hierarchical classifier, HF_Lung_V1 dataset merge, etc.) run after RESULTS.md's baseline, including what worked, what didn't, and why.
