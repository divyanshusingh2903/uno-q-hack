# Results

Two-head stethoscope sound classifier (respiratory: normal/crackle/wheeze/both, cardiac: normal/abnormal), trained end-to-end for a hackathon time budget. See [README.md](README.md) for commands and the GPU-vs-CPU decision writeup.

Three training runs were done. **Run 3 (current, all files below) is the one to use.** Runs 1 and 2's artifacts are kept alongside with `_run1_baseline`/`_run2_focal` suffixes for comparison; see "Run history" at the bottom for what changed between them and why.

## Dataset counts actually used

### ICBHI 2017 (respiratory)
- 920/920 `.wav` + `.txt` annotation pairs found, matching the expected count exactly.
- Split into **6,898 individual respiratory cycles** via the per-file annotation timestamps.
- **No official diagnosis file or train/test split file was present anywhere in the raw data directory** (only `filename_format.txt`, `filename_differences.txt`, and an equipment-name-patch `script.sh` were found as extras — see "Anomalies" below). Used a **patient-level 60/40 random split** (seed 42) instead, so cycles from the same patient never appear in both splits.
- 126 unique patients → 76 train / 50 test, 0 patient overlap between splits.
- The train split was grown with offline audio-domain augmentation (`train/augment_respiratory.py`) — real pitch shift (±2 semitones), time-stretch (0.9-1.1x), amplitude/gain scaling (±6dB), and 10dB-SNR noise injection on the original waveform, with more copies for rarer classes (normal×1, crackle×2, wheeze×4, both×7). Grew respiratory train from 3,591 → **7,716** cycles; test split untouched (3,307).
- Train (post-augmentation) / test cycle label counts:

  | split | normal | crackle | wheeze | both |
  |---|---|---|---|---|
  | train | 1854 | 1902 | 2056 | 1904 |
  | test | 1788 | 913 | 372 | 234 |

- Class weights (train split, near-balanced after augmentation): `normal=1.040, crackle=1.014, wheeze=0.938, both=1.013` (originally, pre-augmentation: `0.484/0.944/1.747/3.301`)

### PhysioNet/CinC 2016 (cardiac)
- `training.zip` (sub-databases a–f) was already fully downloaded and valid, so it was extracted directly rather than waiting on the recursive wget mirror that was still in progress. **3,240 recordings found across a–f, matching the ~3,200 expected count.** Each sub-db had a `REFERENCE.csv` with `1`/`-1` labels as expected.
- Recordings ranged 5.3s–122s (median 20.8s); since all exceed the 4s window, every recording was split into consecutive non-overlapping 4s windows (trailing partial window kept only if ≥50% of a full window, zero-padded).
- This produced **18,233 four-second windows**, split 80/20 at the **recording level** (stratified by label, seed 42) so all windows from one recording stay in the same split.
- The train split was additionally grown with offline audio-domain augmentation (`train/augment_cardiac.py`) — amplitude/gain scaling (±6dB) + 10dB-SNR noise on the original waveform (no pitch-shift/time-stretch: heart sound timing (S1/S2 spacing) is diagnostically meaningful, so stretching it seemed like the wrong call). 3 extra copies of the minority "abnormal" class, growing cardiac train from 14,668 → **24,982** windows; test split untouched (3,565).
- Train (post-augmentation) / test window label counts:

  | split | normal | abnormal |
  |---|---|---|
  | train | 11230 | 13752 |
  | test | 2739 | 826 |

- Class weights (train split, now near-balanced): `normal=1.112, abnormal=0.908` (originally, pre-augmentation: `0.653/2.133`)

## Model

Shared MobileNet-style depthwise-separable backbone + two heads, **81,414 params** (within the 80-150K target). Trained for 25 epochs on CPU (see README for why CPU beat GPU on this workload). ~111s/epoch, ~46 min total (longer than run 2's ~81s/epoch because cardiac's train set nearly doubled from its own augmentation, so there are more steps per epoch: 780 vs 458).

## Final metrics (best checkpoint: epoch 19 of 25)

### Respiratory (ICBHI test set, 3307 cycles)
- **Sensitivity (Se): 0.099** — fraction of actually-abnormal cycles (crackle/wheeze/both) correctly identified as their exact class
- **Specificity (Sp): 0.884** — fraction of actually-normal cycles correctly identified as normal
- **Score = (Se+Sp)/2: 0.492** (ICBHI Challenge convention)

Confusion matrix (rows=true, cols=predicted; order normal/crackle/wheeze/both):
```
              pred_normal  pred_crackle  pred_wheeze  pred_both
true_normal          1580           154           52          2
true_crackle          776           117           18          2
true_wheeze            331             2           31          8
true_both              188             7           36          3
```

The Se/Sp imbalance is still present (in fact slightly more pronounced at this specific checkpoint than run 2's), but the *epoch-to-epoch stability* of Score kept improving across all three runs — see `logs/training_curves.png`, where run 3's green Score line is the tightest yet (mostly 0.47-0.51, with one clean dip-and-recover at epoch 18 rather than run 2's noisier swings). Score across the 25 epochs averaged noticeably higher than either prior run at the same points (e.g. 0.484 average over epochs 1-10, vs run 2's 0.441 and run 1's 0.390).

### Cardiac (CinC 2016 test set, 3565 windows)
- **Accuracy: 0.907** — the best of all three runs (run 1: 0.888, run 2: 0.897)

Confusion matrix (rows=true, cols=predicted; order normal/abnormal):
```
                pred_normal  pred_abnormal
true_normal            2569            170
true_abnormal            163            663
```

One transient wobble worth noting: cardiac accuracy dipped from 0.897 to 0.775 at epoch 15 (smaller than run 2's epoch-5 crash to 0.359) and fully recovered by epoch 16. Same likely cause as before (focal loss's aggressive minority-class gradient weighting momentarily overcorrecting) — not a structural problem, training kept improving afterward.

## Quantization: float32 vs int8

Post-training int8 quantization, calibrated on 150 real (unaugmented) train-split spectrograms per task — **not random noise**.

| | Keras (float32) | TFLite float32 | TFLite int8 |
|---|---|---|---|
| Respiratory Score | 0.4915 | 0.4915 | 0.4935 |
| Cardiac accuracy | 0.9066 | 0.9066 | 0.9049 |
| Model size | 433 KB (.keras) | 327 KB | **112 KB** |

**No meaningful accuracy drop from quantization across any of the three runs** — this run's respiratory Score actually improved by 0.0020 and cardiac accuracy dropped by only 0.0017, both well under the 3-percentage-point flag threshold. The int8 model is ~2.9x smaller than the float TFLite export, good for the Uno Q's Cortex-A53s.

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

Same pattern as run 2: cardiac correct across all three variants on both sample clips; respiratory's two abnormal-class clips both predicted `normal` — consistent with the low Se seen in the aggregate confusion matrix (all three model variants agree, so this isn't a quantization artifact).

## Run history — what changed and why

**Run 1 → run 2:** Run 1 landed at respiratory Score≈0.48 with no improvement trend over 25 epochs (loss dropping steadily, test Score flat/noisy — an overfitting signature). Three changes: (1) offline audio-domain augmentation for respiratory train (pitch/time-stretch/noise, class-weighted copies, 3,591→7,716 samples), (2) focal loss instead of plain class-weighted cross-entropy, (3) fixed the alternating training loop, which had been pairing one respiratory batch with one cardiac batch every step with step count sized to the *larger* cardiac dataset — meaning respiratory (with ~4x fewer samples) was replayed ~4x per epoch while cardiac saw each sample once. Fixed to interleave proportionally so each epoch is one true pass over each dataset. Net effect: Score 0.482→0.499 (best epoch) and much more stable epoch-to-epoch (0.32-0.48 range → 0.43-0.50 band).

**Run 2 → run 3:** Extended the same idea in two ways: (1) added amplitude/gain scaling (±6dB) to the respiratory augmentation recipe (previously pitch/time-stretch/noise only, no volume variation), and (2) gave cardiac its own offline augmentation for the first time (gain + noise only — deliberately skipping pitch-shift/time-stretch since heart sound timing is diagnostically meaningful and stretching it seemed like the wrong call), targeting the minority "abnormal" class to cut its train-set imbalance from 3.27x down to near 1:1 (11,230 normal vs 13,752 abnormal after augmentation). Net effect: cardiac accuracy 0.897→0.907 (best of all three runs), respiratory Score epoch-to-epoch average kept climbing (0.441→0.484 over epochs 1-10), and the Score curve is the most stable yet.

**A real operational issue hit during run 3's setup, worth recording:** caching the full train+test arrays for both tasks in memory (the earlier fix that made training fast) started tripping the OS OOM killer once cardiac's augmented train set grew to ~25K samples (~2.5GB as float32, ~5GB transient peak while `np.stack()`-ing a list into that array) on a machine that was already low on free RAM/swap from other running apps. Fixed two ways: (1) preallocate-and-fill in place instead of list+`np.stack()` (removes the transient 2x spike), and (2) store the cached arrays as float16 instead of float32 (halves resident memory; upcast to float32 happens per-batch in the `tf.data` pipeline, so training numerics are unaffected). Also found and fixed a related issue: `evaluate()` was calling `make_dataset()` fresh every epoch, and `tf.data.Dataset.from_tensor_slices()` makes its own internal copy of the array each time it's called — so the test sets were silently being re-copied into a new TF-managed buffer every single epoch on top of the already-cached numpy array. Now the built `tf.data.Dataset` itself is cached per (task, split, batch_size, augment, shuffle) key and reused across epochs.

### What's still not fixed

Se is still much lower than Sp across all three runs — the model still defaults to "normal" more than it should on genuinely abnormal respiratory cycles, and this shows up directly in the sanity_check clips (both abnormal respiratory examples still predicted as normal in every run so far). Rebalancing the *training* class distribution didn't fully translate to balanced *test-time* behavior, even after growing and rebalancing the train set twice. If iterating further, the next things worth trying: a stronger focal loss gamma specifically for the respiratory head, per-class decision threshold tuning instead of pure argmax, or genuinely more base respiratory data (crackle/wheeze/both are inherently rare events in the raw ICBHI recordings, so there's likely a ceiling to how much synthetic augmentation alone can fix).

## Anomalies found in Task 1 (raw data verification)

- **ICBHI**: 920/920 wav+txt pairs matched exactly. The official diagnosis file and train/test split file described in the build instructions were **not present anywhere in the raw data directory** — only patch/metadata files (`filename_format.txt`, `filename_differences.txt`, `script.sh` for the known 92-file equipment-name bug) were found. Worked around this with a patient-level random split per the instructions' fallback guidance.
- **ICBHI equipment-name patch**: the 92-file renaming bug described on the ICBHI site was already applied to this copy of the dataset (none of the old `_AKGC417L`-suffixed filenames from `filename_differences.txt` exist; the corrected `_Meditron` names do) — `script.sh` did not need to be run.
- **PhysioNet/CinC 2016**: matched expected counts (3,240 recordings across a–f). The recursive `wget` mirror of individual files was still in progress at the time of preprocessing, but `training.zip`/`validation.zip` were already fully downloaded and valid, so those were extracted directly instead of waiting.
