# Experiments log: respiratory improvement work

This documents everything tried after [RESULTS.md](RESULTS.md)'s three baseline
runs, in which the shared multi-task model landed at respiratory Score=0.4915
(barely above the ~0.50 "always predict normal" floor) while cardiac was
already near-SOTA (accuracy=0.907, Se=0.803/Sp=0.938/Score≈0.870 — matching
the official 2016 challenge winner's 0.8602). All Se/Sp/Score numbers below
use the ICBHI Score convention: Sp = correct "normal" cycles / all normal
cycles, Se = correct *exact-class* abnormal cycles / all abnormal cycles,
Score = (Se+Sp)/2. Raw run logs are gitignored (`logs/<script>_<id>/`,
regeneratable); this file is the durable record of what was tried and found.

## Summary table

| # | Experiment | Result | Verdict |
|---|---|---|---|
| 1 | SOTA literature comparison | Cardiac at/above official challenge winner; respiratory far below published SOTA (Blnet 0.727, CycleGuardian 0.633, AS-ViT 0.693) | Informational — see "Why we can't match SOTA" below |
| 2 | Ablation: shared vs. respiratory-only backbone | Solo model Score=0.4977 vs shared model's 0.4915 — no real difference | Ruled out negative transfer; split into two independent models anyway (cardiac was fine either way) |
| 3 | Cardiac: standalone training script | `train_cardiac_only.py` built, smoke-tested on real data — **not yet run to a full completed checkpoint** | Open item |
| 4 | YAMNet transfer learning, v1 (embeddings only) | Teacher oscillated between degenerate all-normal/all-abnormal, best Score 0.5063 | Broken — fixed in v2 |
| 5 | YAMNet transfer learning, v2 (+ AudioSet class scores, LR decay, floor-gated checkpoint selection) | Teacher Score 0.4489; **distilled student Score 0.5220** (Se 0.099→0.268, Sp 0.884→0.776) | **Best working result so far** |
| 6 | Per-class threshold tuning (original shared model) | 0.492 → 0.489 (no improvement) | No effect — bottleneck is representation, not decision boundary |
| 7 | Per-class threshold tuning (distilled model) | 0.522 → 0.504 (worse) | Overfits its validation carve-out; don't use |
| 8 | Two-stage hierarchical classifier | Stage1 gate 0.573, Stage2 subtype 0.688 accuracy, **combined 0.4646** — worse than the flat model | Stage 1's binary train distribution ended up 73% abnormal/27% normal (augmentation recipe was tuned for the 4-way problem); reverted to flat model |
| 9 | ICBHI split 60/40 → 80/20 | 101/25 patient split vs. 76/50 | Also found: literature doesn't consistently use one "official" split either (RespireNet uses its own 5-fold CV) |
| 10 | Hardware research (Uno Q vs. alternatives) | Uno Q (QRB2210) already has an Adreno GPU + Hexagon DSP marketed for AI accel, unused; alternatives compared (Pi 5+AI Kit, RK3588 boards, Khadas VIM3 Pro) | Informational — deferred, kept current small-model budget |
| 11 | HF_Lung_V1 dataset merge, naive | 34,092 pseudo-cycles added (77% of train set) → teacher Score **dropped** to 0.2980 | Regression — bandwidth mismatch (4kHz vs 16kHz) + domain shift |
| 12 | HF_Lung_V1 merge, fixed (band-limit ICBHI train to 2kHz + subsample to 10K cycles) | Teacher Score 0.3998; distilled student Score **0.5157** | Close to but did not clearly beat #5's 0.522 — dropped per instruction, reverted to ICBHI-only |
| 13 | Checkpoint-selection methodology bug found | Raw-Score-maximization can pick a "mostly trivial" epoch (Se=0.06/Sp=0.94/Score=0.4999) over a genuinely balanced one (Se=0.48/Sp=0.49/Score=0.489) in the same run | **Unresolved** — current `stetho_resp_distilled_best.keras` is from an under-selected epoch, needs re-selection |

## 1. SOTA literature comparison

Compared against published ICBHI 2017 results: Blnet (Score 0.727), CycleGuardian
(0.633), AS-ViT (0.693, 80:20 split). Reasons our number is structurally far
below these, not just a tuning gap:
- **Model size**: this project targets ~65-150K params for on-device Uno Q
  deployment; published SOTA methods run 10-50x larger (transformer/ResNet
  backbones, often pretrained then fully fine-tuned).
- **Depth of transfer learning**: this project uses a *frozen* YAMNet +
  small trainable head; SOTA papers often fully fine-tune, or use
  self-supervised pretraining directly on lung-sound-domain audio
  (CycleGuardian).
- **Split comparability**: no single "official" ICBHI split is consistently
  used across the literature (see item 9) — reported numbers aren't fully
  apples-to-apples across papers either.
- **Iteration budget**: published numbers reflect far more hyperparameter
  search / ensembling than the handful of runs here.

Cardiac, by contrast, is genuinely competitive: Score≈0.870 vs. the official
2016 challenge winner's 0.8602, on a model orders of magnitude smaller.

## 2. Ablation: does the shared backbone hurt respiratory?

`train/ablation_resp_only.py` — identical backbone/hyperparameters to the
shared model, cardiac head and all cardiac gradients removed entirely.
Result: best epoch 3, **Score=0.4977** (Se=0.003, Sp=0.993) — statistically
indistinguishable from the shared model's 0.4915, and the "best" epoch had
nearly collapsed to predicting "normal" universally. Conclusion: the shared
backbone was not the bottleneck; the respiratory task/recipe itself was.

## 3-5. Two-model split + YAMNet transfer learning

Given #2, cardiac and respiratory were split into independent models
(`train_cardiac_only.py` for cardiac — architecture ported 1:1 from the
shared model's cardiac path, not yet run to a full checkpoint in this
session). For respiratory, pursued transfer learning from YAMNet
(AudioSet-pretrained, frozen) + knowledge distillation into the deployable
65K-param model:

- **v1 (broken)**: teacher used only YAMNet's 1024-d mean-pooled embedding.
  Training oscillated between two degenerate solutions (Se≈0.55/Sp≈0.07 and
  Se≈0.04/Sp≈0.95) rather than converging. Best raw Score 0.5063, but not a
  real decision boundary — the first distillation attempt on this teacher's
  soft labels picked epoch 1 (the trivial classifier) as "best".
- **Root cause found**: AudioSet has `Wheeze` (class 37) and `Crackle`
  (class 293) as *literal output classes* — YAMNet was already trained to
  detect exactly the two hardest classes here, and the teacher was throwing
  that signal away.
- **v2 (fixed)**: added YAMNet's raw 521-way AudioSet class scores
  (max-pooled over frames) to the teacher's input (1024+521=1545-d total),
  lowered + decayed the learning rate (was a flat 1e-3, now 3e-4 with
  exponential decay), and added a floor-gated checkpoint selector requiring
  Se and Sp both ≥0.05 before accepting a checkpoint (prevents picking a
  degenerate all-one-class epoch just because it scores highest).
  Result: teacher Score 0.4489, stable non-oscillating training.
  **Distilled student: Score 0.5220** (Se 0.099→0.268, Sp 0.884→0.776) —
  the best working respiratory result to date, deployed as
  `models/stetho_resp_distilled_best.keras`.

## 6-7. Threshold tuning

`train/tune_resp_thresholds.py` replaces plain argmax with
argmax(probs × per-class weight), weights found via random search on a
validation carve-out from train (patient-level, non-augmented cycles only —
an earlier version of this script accidentally tuned against the augmented/
rebalanced train distribution instead of the natural one, found and fixed
during this work).

- On the original shared model: 0.492 → 0.489 (no improvement).
- On the distilled model (#5): 0.522 → 0.504 (worse) — validation Score was
  0.560 but test Score was 0.504, a large train/test gap indicating the
  search overfit its (small, ~1100-cycle) validation carve-out.

Conclusion: the bottleneck is the underlying feature representation, not
the decision rule — don't use tuned thresholds on top of the current model.

## 8. Two-stage hierarchical classifier

Tried the structural idea several SOTA papers (Blnet) use: a binary
normal-vs-abnormal gate (Stage 1), then a 3-way crackle/wheeze/both
classifier only on cycles Stage 1 flags abnormal (Stage 2). Both stages
reused the same distillation recipe as #5 (soft labels derived from the
existing teacher by marginalizing/renormalizing its 4-way probabilities —
no need to retrain the teacher for this).

Result: Stage 1 alone reached Score=0.573, Stage 2 alone reached 68.8%
accuracy on its 3-way problem — reasonable in isolation. **Combined
pipeline: Se=0.538, Sp=0.391, Score=0.4646** — worse than the flat model.

Root cause: the combined pipeline's Sp is entirely determined by Stage 1
alone (a false-positive gate decision can never become "normal" again at
Stage 2). Stage 1's binary training data ended up ~73% abnormal / 27%
normal, because the existing per-class augmentation recipe was tuned to
balance the *original 4-way problem* (bringing crackle/wheeze/both up to
match normal's count individually) — collapsing those three into one
"abnormal" class after augmentation makes abnormal the majority class,
opposite the raw data's real distribution. The gate learned to over-trigger
on "abnormal" as a result. Not fixed; reverted to the flat model.

## 9. ICBHI split: 60/40 → 80/20

Changed `preprocess/preprocess.py`'s respiratory split from a random
patient-level 60/40 to 80/20 (matching cardiac's ratio), per explicit
request — 101/25 patient split instead of 76/50.

While researching official-split comparability for item 1, traced
RespireNet's (a well-cited reference implementation) `data/patient_list_foldwise.txt`
into its `train.py` and found it's their own 5-fold cross-validation split,
not a literal official-file 60/40 split. This suggests the "one official
split" that papers report against is less standardized in practice than
assumed — several prominent implementations define their own protocol,
likely for the same reason this project doesn't have the file (it isn't
reliably bundled with public copies of the dataset).

## 10. Hardware research (deferred)

User is evaluating cheap-but-powerful consumer hardware for a future
product beyond the hackathon. Found the currently-targeted Arduino Uno Q
(Qualcomm Dragonwing QRB2210) already ships with 4GB RAM, an Adreno 702
GPU, and a Hexagon DSP marketed for AI acceleration — none of which this
project's pipeline currently uses (only plain CPU int8 TFLite inference).
Compared alternatives (Raspberry Pi 5 + AI Kit/Hailo-8L 13 TOPS, RK3588
boards at 6 TOPS, Khadas VIM3 Pro at 5 TOPS/2.2W idle) for context. No
code changes made — model size budget (~65-150K params) kept as-is per
explicit instruction; this is parked for a later decision.

## 11-12. HF_Lung_V1 dataset merge attempt

[HF_Lung_V1](https://gitlab.com/techsupportHF/HF_Lung_V1) (CC BY 4.0,
9,765 recordings from 279 patients — larger than ICBHI's 6,898 cycles/126
patients) was cloned and ingested via `preprocess/preprocess_hf_lung.py`.
It has no ICBHI-style cycle annotations, so pseudo-cycles were derived from
consecutive inhalation (`I`) events, with crackle/wheeze presence
determined by overlap with `D` (discontinuous adventitious sound = ICBHI's
"crackle") and `Wheeze`/`Rhonchi`/`Stridor` (folded into ICBHI's "wheeze"
bucket) event labels. Both of HF_Lung_V1's own train/test folders were
folded into *our* train split only, so the ICBHI-derived test set stayed
the uncontaminated eval truth throughout.

- **Naive merge**: all 34,092 derived cycles added (77% of the resulting
  44,363-cycle train set). Teacher Score **dropped** from 0.4489 to
  **0.2980** — a clear regression, evaluated on the identical, untouched
  ICBHI test set. Root cause: HF_Lung_V1 was recorded at 4kHz vs ICBHI's
  16kHz; upsampling doesn't recover real bandwidth, so ~2kHz+ becomes a
  trivial "which dataset is this" shortcut for 77% of training data. Also
  a real population/domain shift (Taiwanese ICU/respiratory-care-ward
  patients vs. ICBHI's general pulmonology outpatients).
- **Fix attempt**: (a) band-limited ICBHI's *train* cycles only (never
  test) to 2kHz with a zero-phase Butterworth low-pass filter
  (`preprocess.py`'s `low_pass_filter()` / `--band_limit_train`), removing
  the bandwidth shortcut; (b) subsampled HF_Lung_V1 to 10,000 cycles
  (stratified by label) so it doesn't dominate the gradient — resulting
  20,271-cycle train set is a roughly 50/50 ICBHI/HF_Lung_V1 mix.
  Result: teacher Score improved to 0.3998, and the **distilled student
  reached Score=0.5157** — clearly better than the naive merge, but still
  not a clear win over #5's 0.5220 (a ~0.006 gap, within the run-to-run
  noise observed across nominally-identical reruns — see item 13).
- **Decision**: per explicit instruction ("if not, drop it"), reverted the
  data pipeline to ICBHI-only. HF_Lung_V1 data remains available at
  `data/raw/HF_Lung_V1/` and the ingestion/band-limiting code is intact
  (`preprocess_hf_lung.py`, `--band_limit_train` flags on `preprocess.py`/
  `augment_respiratory.py`/`extract_resp_waveforms.py`) if revisited later
  — e.g. with multiple seeds per condition to separate real effect from
  noise, which a single run each can't do.

## 13. Checkpoint-selection methodology issue (found, not yet fixed)

Discovered while sanity-checking the ICBHI-only revert run: the
floor-gated selector (item 5's fix — require Se and Sp both ≥0.05) stops
*fully* degenerate checkpoints but is too permissive to catch "mostly
trivial" ones. In that run, epoch 5 (Se=0.060, Sp=0.940, Score=0.4999) was
selected over epoch 9 (Se=0.484, Sp=0.494, Score=0.489) — the latter is
obviously the more useful, better-balanced model, but scored a hair lower
on raw Score. **This means the currently-saved
`models/stetho_resp_distilled_best.keras` is likely from a similarly
under-selected epoch, not the run's real best.** Needs either a better
selection criterion (e.g. maximize `min(Se, Sp)` instead of raw Score) or
manual re-selection before treating any current checkpoint as final.

## Current state

- **Cardiac**: `train/train_cardiac_only.py` exists and is verified against
  real data but has not been run to a completed checkpoint this session —
  open item.
- **Respiratory**: data pipeline reverted to ICBHI-only (10,271 train /
  1,878 test cycles). Best *known* result is Score=0.5220 (item 5), but the
  currently-saved checkpoint on disk is from a later, under-selected rerun
  — needs the item 13 fix + a clean rerun before calling anything final.
- **Not deployed anywhere yet**: none of this has been exported to TFLite
  or run through `make_sanity_check.py` since the original shared-model
  baseline in RESULTS.md.
