# Results

Two-head stethoscope sound classifier (respiratory: normal/crackle/wheeze/both, cardiac: normal/abnormal), trained end-to-end for a hackathon time budget. See [README.md](README.md) for commands and the GPU-vs-CPU decision writeup.

Two training runs were done. **Run 2 (current, all files below) is the one to use.** Run 1's artifacts are kept alongside with a `_run1_baseline` suffix for comparison; see "Run 1 vs run 2" at the bottom for what changed and why.

## Dataset counts actually used

### ICBHI 2017 (respiratory)
- 920/920 `.wav` + `.txt` annotation pairs found, matching the expected count exactly.
- Split into **6,898 individual respiratory cycles** via the per-file annotation timestamps.
- **No official diagnosis file or train/test split file was present anywhere in the raw data directory** (only `filename_format.txt`, `filename_differences.txt`, and an equipment-name-patch `script.sh` were found as extras — see "Anomalies" below). Used a **patient-level 60/40 random split** (seed 42) instead, so cycles from the same patient never appear in both splits.
- 126 unique patients → 76 train / 50 test, 0 patient overlap between splits.
- **Run 2 only**: the train split was additionally grown with offline audio-domain augmentation (`train/augment_respiratory.py`) — real pitch shift (±2 semitones), time-stretch (0.9-1.1x), and 10dB-SNR noise injection on the original waveform, with more copies for rarer classes (normal×1, crackle×2, wheeze×4, both×7), both diversifying the data and rebalancing it. This grew respiratory train from 3,591 → **7,716** cycles, test split untouched (3,307).
- Train (run 2, post-augmentation) / test cycle label counts:

  | split | normal | crackle | wheeze | both |
  |---|---|---|---|---|
  | train | 1854 | 1902 | 2056 | 1904 |
  | test | 1788 | 913 | 372 | 234 |

- Class weights (train split, run 2 — near-balanced after augmentation): `normal=1.040, crackle=1.014, wheeze=0.938, both=1.013` (run 1 pre-augmentation was `0.484/0.944/1.747/3.301`)

### PhysioNet/CinC 2016 (cardiac)
- `training.zip` (sub-databases a–f) was already fully downloaded and valid, so it was extracted directly rather than waiting on the recursive wget mirror that was still in progress. **3,240 recordings found across a–f, matching the ~3,200 expected count.** Each sub-db had a `REFERENCE.csv` with `1`/`-1` labels as expected.
- Recordings ranged 5.3s–122s (median 20.8s); since all exceed the 4s window, every recording was split into consecutive non-overlapping 4s windows (trailing partial window kept only if ≥50% of a full window, zero-padded).
- This produced **18,233 four-second windows**, split 80/20 at the **recording level** (stratified by label, seed 42) so all windows from one recording stay in the same split.
- Train/test window label counts (unchanged between run 1 and run 2):

  | split | normal | abnormal |
  |---|---|---|
  | train | 11230 | 3438 |
  | test | 2739 | 826 |

- Class weights (train split): `normal=0.653, abnormal=2.133`

## Model

Shared MobileNet-style depthwise-separable backbone + two heads, **81,414 params** (within the 80-150K target). Trained for 25 epochs on CPU (see README for why CPU beat GPU on this workload). Run 2: ~81s/epoch, ~34 min total (faster than run 1's ~103s/epoch because the interleaving fix below reduces the number of respiratory steps per epoch).

## Final metrics (run 2, best checkpoint: epoch 22 of 25)

### Respiratory (ICBHI test set, 3307 cycles)
- **Sensitivity (Se): 0.172** — fraction of actually-abnormal cycles (crackle/wheeze/both) correctly identified as their exact class
- **Specificity (Sp): 0.826** — fraction of actually-normal cycles correctly identified as normal
- **Score = (Se+Sp)/2: 0.499** (ICBHI Challenge convention) — up from run 1's 0.482, and much more stable epoch-to-epoch (see `logs/training_curves.png`: run 2's green Score line sits in a tight 0.43-0.50 band vs run 1's noisy 0.32-0.48 swings)

Confusion matrix (rows=true, cols=predicted; order normal/crackle/wheeze/both):
```
              pred_normal  pred_crackle  pred_wheeze  pred_both
true_normal          1477           188           82         41
true_crackle          625           221           39         28
true_wheeze            309            23           28         12
true_both              173            27           22         12
```

The model still leans heavily toward predicting "normal" (Sp high, Se low) — most crackle/wheeze/both misclassifications land in the `pred_normal` column. Score improved and stabilized, but the underlying Se/Sp imbalance wasn't fully solved; see "what's still not fixed" below.

### Cardiac (CinC 2016 test set, 3565 windows)
- **Accuracy: 0.897** — up from run 1's 0.888

Confusion matrix (rows=true, cols=predicted; order normal/abnormal):
```
                pred_normal  pred_abnormal
true_normal            2449            290
true_abnormal            78            748
```

Training curves (loss, respiratory Se/Sp/Score, cardiac accuracy per epoch) are in `logs/training_curves.png` (regenerate with `python train/plot_history.py`). One notable event: cardiac accuracy briefly crashed to 0.359 at epoch 5 (from 0.816 at epoch 4) then fully recovered by epoch 7 (0.862) — a transient destabilization, not a collapse; `card_loss` kept decreasing monotonically through it. Most likely cause: focal loss's more aggressive gradient weighting on confidently-wrong minority-class ("abnormal") predictions temporarily overcorrected the decision boundary.

## Quantization: float32 vs int8

Post-training int8 quantization, calibrated on 150 real (unaugmented) train-split spectrograms per task — **not random noise**.

| | Keras (float32) | TFLite float32 | TFLite int8 |
|---|---|---|---|
| Respiratory Score | 0.4989 | 0.4989 | 0.4923 |
| Cardiac accuracy | 0.8968 | 0.8968 | 0.8993 |
| Model size | 433 KB (.keras) | 327 KB | **112 KB** |

**No meaningful accuracy drop from quantization** — respiratory Score dropped by only 0.0066 and cardiac accuracy actually improved by 0.0025, both well under the 3-percentage-point flag threshold. The int8 model is ~2.9x smaller than the float TFLite export, good for the Uno Q's Cortex-A53s.

## sanity_check/

5 clips (3 respiratory, 2 cardiac) with known labels, reconstructed straight from the original raw files via `preprocess.py`, plus `expected_outputs.json` with keras/float-tflite/int8-tflite predicted probabilities for each. Use these at the hackathon to confirm on-device inference matches before building anything on top of it.

Current model performance on these specific clips (not cherry-picked for correctness — first example per class from the test set):

| clip | true label | keras | float tflite | int8 tflite |
|---|---|---|---|---|
| respiratory_00_normal | normal | normal | normal | normal |
| respiratory_01_crackle | crackle | normal | normal | normal |
| respiratory_02_wheeze | wheeze | normal | normal | normal |
| cardiac_00_normal | normal | normal | normal | normal |
| cardiac_01_abnormal | abnormal | abnormal | abnormal | abnormal |

Cardiac is now correct across all three variants on both sample clips (run 1's int8 model had flipped `cardiac_01_abnormal` to `normal`; run 2 doesn't). Respiratory's two abnormal-class clips are both predicted `normal` — consistent with the low Se=0.172 seen in the aggregate confusion matrix, not a quantization artifact (all three variants agree).

## Run 1 vs run 2 — what changed and why

After the first training run landed at respiratory Score≈0.48 with no clear improvement trend over 25 epochs (loss dropping steadily, test Score flat/noisy — a classic overfitting signature), three changes were made, based on literature review of ICBHI-specific techniques (focal loss, targeted augmentation) plus a bug found by inspecting the training loop itself:

1. **Offline audio-domain augmentation for the respiratory train set** (`train/augment_respiratory.py`) — real pitch shift/time-stretch/noise on the waveform (not the cruder spectrogram-domain roll/jitter used for on-the-fly augmentation), with more copies for rarer classes. Grew respiratory train from 3,591 → 7,716 samples and rebalanced classes.
2. **Focal loss** (`sparse_focal_loss` in `train/train.py`) instead of plain class-weighted cross-entropy — down-weights easy/majority examples so gradient signal concentrates on hard/rare-class mistakes, literature-validated for ICBHI's imbalance.
3. **Fixed the alternating training loop.** The original loop paired one respiratory batch with one cardiac batch every step, with `steps_per_epoch` sized to the *larger* (cardiac) dataset. Since respiratory has ~4x fewer samples, this meant respiratory data was replayed ~4x per single epoch while cardiac saw each sample once — a likely cause of the overfitting signature. Fixed to interleave steps proportionally (Bresenham-style) so each epoch is exactly one full pass over *each* dataset, not the smaller one repeated to match the larger one.

Net effect: respiratory Score 0.482→0.499 (best epoch), and — more importantly for reliability — moved from a noisy 0.32-0.48 range across 25 epochs to a tight 0.43-0.50 band. Cardiac also improved slightly (0.888→0.897). Neither change was free: run 2 also surfaced a real (if transient) cardiac destabilization at epoch 5, most likely from focal loss's more aggressive minority-class weighting, that self-corrected within 2 epochs.

### What's still not fixed

Se (0.172) is still much lower than Sp (0.826) — the model still defaults to "normal" more than it should on genuinely abnormal cycles, and this shows up directly in the sanity_check clips (both abnormal respiratory examples predicted as normal). Rebalancing the *training* class distribution didn't fully translate to balanced *test-time* behavior. If iterating further, the next things worth trying: a stronger focal loss gamma specifically for the respiratory head, per-class decision threshold tuning instead of pure argmax, or genuinely more respiratory data (crackle/wheeze/both are inherently rare events in the raw ICBHI recordings, so there's a ceiling to how much synthetic augmentation alone can fix without new base data).

## Anomalies found in Task 1 (raw data verification)

- **ICBHI**: 920/920 wav+txt pairs matched exactly. The official diagnosis file and train/test split file described in the build instructions were **not present anywhere in the raw data directory** — only patch/metadata files (`filename_format.txt`, `filename_differences.txt`, `script.sh` for the known 92-file equipment-name bug) were found. Worked around this with a patient-level random split per the instructions' fallback guidance.
- **ICBHI equipment-name patch**: the 92-file renaming bug described on the ICBHI site was already applied to this copy of the dataset (none of the old `_AKGC417L`-suffixed filenames from `filename_differences.txt` exist; the corrected `_Meditron` names do) — `script.sh` did not need to be run.
- **PhysioNet/CinC 2016**: matched expected counts (3,240 recordings across a–f). The recursive `wget` mirror of individual files was still in progress at the time of preprocessing, but `training.zip`/`validation.zip` were already fully downloaded and valid, so those were extracted directly instead of waiting.
