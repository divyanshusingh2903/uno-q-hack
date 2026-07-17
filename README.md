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

# 6. Full training run (~46 min on CPU), logs to logs/train.log
python train/train.py 2>&1 | tee logs/train.log

# 7. Export to TFLite (float + int8 quantized) and compare accuracy
python train/export_tflite.py

# 8. Build sanity_check/ folder (known clips + expected outputs) for on-device verification
python train/make_sanity_check.py
```

## Layout

```
preprocess/preprocess.py       # shared preprocessing (also reusable on-device)
train/model.py                  # two-head model architecture
train/audio_augment_utils.py    # shared gain/noise augmentation primitives
train/augment_respiratory.py    # offline audio-domain augmentation for respiratory train set
train/augment_cardiac.py        # offline audio-domain augmentation for cardiac train set
train/train.py                  # multi-task alternating training loop (focal loss)
train/plot_history.py           # loss/Se/Sp/Score/accuracy curves -> logs/training_curves.png
train/export_tflite.py          # TFLite export + int8 quantization + comparison
train/make_sanity_check.py      # builds sanity_check/ deliverable
train/smoke_test.py             # quick shape/pipeline check before full training
data/processed/                 # preprocessed .npy spectrograms + metadata.csv (gitignored, regenerate via steps 1-3)
models/                         # trained .keras and .tflite models (gitignored, regenerate via steps 6-7)
sanity_check/                    # known-good test clips + expected model outputs
logs/                            # training logs, metrics json, training_curves.png
```

## Memory note

`train.py` caches the full train+test spectrogram arrays for both tasks in RAM for training speed (avoids a per-sample disk-read bottleneck). With the fully augmented datasets (~33K samples total) this is a few GB resident — comfortable on a machine with free headroom, but if you're low on RAM/swap from other running apps, `train/smoke_test.py` and `train/train.py` can get OOM-killed (exit code 137, no Python traceback). Free up memory (close other apps) before running, or check `free -h` if a run silently dies.

See [RESULTS.md](RESULTS.md) for dataset counts, final metrics, and quantization impact once training completes.
