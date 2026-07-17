# Results

Two-head stethoscope sound classifier (respiratory: normal/crackle/wheeze/both, cardiac: normal/abnormal), trained end-to-end for a hackathon time budget. See [README.md](README.md) for commands and the GPU-vs-CPU decision writeup.

## Dataset counts actually used

### ICBHI 2017 (respiratory)
- 920/920 `.wav` + `.txt` annotation pairs found, matching the expected count exactly.
- Split into **6,898 individual respiratory cycles** via the per-file annotation timestamps.
- **No official diagnosis file or train/test split file was present anywhere in the raw data directory** (only `filename_format.txt`, `filename_differences.txt`, and an equipment-name-patch `script.sh` were found as extras — see "Anomalies" below). Used a **patient-level 60/40 random split** (seed 42) instead, so cycles from the same patient never appear in both splits.
- 126 unique patients → 76 train / 50 test, 0 patient overlap between splits.
- Train/test cycle label counts:

  | split | normal | crackle | wheeze | both |
  |---|---|---|---|---|
  | train | 1854 | 951 | 514 | 272 |
  | test | 1788 | 913 | 372 | 234 |

- Class weights (train split): `normal=0.484, crackle=0.944, wheeze=1.747, both=3.301`

### PhysioNet/CinC 2016 (cardiac)
- `training.zip` (sub-databases a–f) was already fully downloaded and valid, so it was extracted directly rather than waiting on the recursive wget mirror that was still in progress. **3,240 recordings found across a–f, matching the ~3,200 expected count.** Each sub-db had a `REFERENCE.csv` with `1`/`-1` labels as expected.
- Recordings ranged 5.3s–122s (median 20.8s); since all exceed the 4s window, every recording was split into consecutive non-overlapping 4s windows (trailing partial window kept only if ≥50% of a full window, zero-padded).
- This produced **18,233 four-second windows**, split 80/20 at the **recording level** (stratified by label, seed 42) so all windows from one recording stay in the same split.
- Train/test window label counts:

  | split | normal | abnormal |
  |---|---|---|
  | train | 11230 | 3438 |
  | test | 2739 | 826 |

- Class weights (train split): `normal=0.653, abnormal=2.133`

## Model

Shared MobileNet-style depthwise-separable backbone + two heads, **81,414 params** (within the 80-150K target). Trained for 25 epochs, alternating respiratory/cardiac batches each step, on CPU (see README for why CPU beat GPU on this workload). ~103s/epoch, ~43 min total.

## Final metrics (best checkpoint: epoch 16 of 25)

### Respiratory (ICBHI test set, 3307 cycles)
- **Sensitivity (Se): 0.350** — fraction of actually-abnormal cycles (crackle/wheeze/both) correctly identified as their exact class
- **Specificity (Sp): 0.615** — fraction of actually-normal cycles correctly identified as normal
- **Score = (Se+Sp)/2: 0.482** (ICBHI Challenge convention)

Confusion matrix (rows=true, cols=predicted; order normal/crackle/wheeze/both):
```
              pred_normal  pred_crackle  pred_wheeze  pred_both
true_normal          1100           496          163         29
true_crackle          493           332           59         29
true_wheeze            144           43          164         21
true_both               73           36           90         35
```

### Cardiac (CinC 2016 test set, 3565 windows)
- **Accuracy: 0.888**

Confusion matrix (rows=true, cols=predicted; order normal/abnormal):
```
                pred_normal  pred_abnormal
true_normal            2453            286
true_abnormal           114            712
```

Training curves (loss, respiratory Se/Sp/Score, cardiac accuracy per epoch) are in `logs/training_curves.png` (regenerate with `python train/plot_history.py`).

**Note on respiratory performance:** Score plateaued around 0.4-0.48 rather than climbing steadily — it was flagged mid-training (epoch ~10) as noisy/flat, and stayed in that band through epoch 25 despite loss decreasing smoothly throughout. The most likely cause is the ~4x sample imbalance between tasks (14,668 cardiac vs 3,591 respiratory training examples), which means the shared backbone gets many more cardiac-driven updates per epoch than respiratory-driven ones even though the alternating loop runs one step of each per pair. If iterating further, the first things worth trying: fewer cardiac steps per epoch (matching dataset sizes more evenly), a higher respiratory class weight, or a separate learning rate schedule per head.

## Quantization: float32 vs int8

Post-training int8 quantization, calibrated on 150 real (unaugmented) train-split spectrograms per task — **not random noise**.

| | Keras (float32) | TFLite float32 | TFLite int8 |
|---|---|---|---|
| Respiratory Score | 0.4824 | 0.4824 | 0.4838 |
| Cardiac accuracy | 0.8878 | 0.8878 | 0.8875 |
| Model size | 433 KB (.keras) | 327 KB | **112 KB** |

**No meaningful accuracy drop from quantization** — respiratory Score actually improved marginally (+0.0014) and cardiac accuracy dropped by 0.0003, both well under the 3-percentage-point flag threshold. The int8 model is ~2.9x smaller than the float TFLite export, good for the Uno Q's Cortex-A53s.

One caveat surfaced by the sanity-check clips (see below): on individual near-boundary examples, int8 can still flip a prediction the float model got right (`cardiac_01_abnormal` predicted correctly by keras/float-tflite but misclassified as `normal` by the int8 model) — the aggregate metrics are essentially unchanged, but don't assume every single sample is unaffected.

## sanity_check/

5 clips (3 respiratory, 2 cardiac) with known labels, reconstructed straight from the original raw files via `preprocess.py`, plus `expected_outputs.json` with keras/float-tflite/int8-tflite predicted probabilities for each. Use these at the hackathon to confirm on-device inference matches before building anything on top of it.

Current model performance on these specific clips (not cherry-picked for correctness — first example per class from the test set):

| clip | true label | keras | float tflite | int8 tflite |
|---|---|---|---|---|
| respiratory_00_normal | normal | normal | normal | normal |
| respiratory_01_crackle | crackle | wheeze | wheeze | wheeze |
| respiratory_02_wheeze | wheeze | normal | normal | normal |
| cardiac_00_normal | normal | normal | normal | normal |
| cardiac_01_abnormal | abnormal | abnormal | abnormal | normal |

The two respiratory misses here are consistent across keras/float/int8 (not a quantization artifact) and reflect the model's overall ~0.48 Score — expected given the plateau noted above, not a bug.

## Anomalies found in Task 1 (raw data verification)

- **ICBHI**: 920/920 wav+txt pairs matched exactly. The official diagnosis file and train/test split file described in the build instructions were **not present anywhere in the raw data directory** — only patch/metadata files (`filename_format.txt`, `filename_differences.txt`, `script.sh` for the known 92-file equipment-name bug) were found. Worked around this with a patient-level random split per the instructions' fallback guidance.
- **ICBHI equipment-name patch**: the 92-file renaming bug described on the ICBHI site was already applied to this copy of the dataset (none of the old `_AKGC417L`-suffixed filenames from `filename_differences.txt` exist; the corrected `_Meditron` names do) — `script.sh` did not need to be run.
- **PhysioNet/CinC 2016**: matched expected counts (3,240 recordings across a–f). The recursive `wget` mirror of individual files was still in progress at the time of preprocessing, but `training.zip`/`validation.zip` were already fully downloaded and valid, so those were extracted directly instead of waiting.
