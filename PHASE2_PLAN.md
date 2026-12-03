# Phase 2 plan — Household Sound Alerts under Speech Overlap

**Status: FROZEN (2026-12-03).** Plan committed before any Phase 2 training (`577652d`); thresholds of all
40 runs frozen in `results/phase2/frozen/` (SHA-256 of each `final.pt`) before the Phase 2 test was run.
Phase 1 (ANALYSIS_PLAN.md, freeze `d9eba2c`, test `1c08264`) is final and is never changed.

## 1. Why a Phase 2
Phase 1 showed three weaknesses in *how the models were trained*:

1. **Epoch picked on a noisy validation score.** Each run kept its best validation epoch; validation AP
   jumps from epoch to epoch (for P-S: validation 0.73, test 0.53).
2. **Little variety in training data.** 24 clips per target sound, always at the same position and level.
3. **Mamba's Δ barely varied** (about 0.025 on speech and on targets; replacing Δ by its mean changed AP by ≤ 0.03).

**Correction to the draft plan.** The draft proposed giving L and M "the standard Mamba Δ initialisation".
Checking the code (`src/models.py`, `SSM.__init__`) showed that Phase 1 **already** uses it: Δ is
log-uniform in [0.001, 0.1] per channel through an inverse-softplus bias, the `dt_proj` weight init
matches Mamba's (uniform ±dt_rank^-0.5), and A uses the S4D-real init. Changing it would change nothing,
so **no Δ change is made**. Weakness 3 is only addressed indirectly (longer cosine training); Step 8 measures
whether Δ now varies more. A side benefit: R1 changes **only the training process**, for all four models alike,
so R1 − Phase 1 is not confounded by an architecture change.

## 2. Recipes (code: `src/phase2.py`, notebook: `08_phase2_train.ipynb`)

| | R1 | R2 |
|---|---|---|
| Epochs | exactly 40, no early stopping | same |
| Learning rate | Adam, cosine 1e-3 → 0 (per epoch, T_max = 40) | same |
| Model kept | **final epoch** (validation only logged) | same |
| Augmentation | none | see below |

**R2 augmentation** (training data only, identical for every model, separate random generator so R1 and R2
see the same base speech mixtures for the same seed):

| Augmentation | Exact setting |
|---|---|
| Time shift | circular roll of the ESC clip, uniform over the 5 s, before speech mixing |
| Household background | p = 0.3; one ESC-50 clip of rain, wind, vacuum_cleaner, washing_machine, engine or crackling_fire, **folds 1–3 only**, randomly rolled, 10–30 dB (uniform) below the mix (active power) |
| Gain | whole mix × uniform −6…+6 dB (after background), then the usual anti-clipping scale |
| Frequency masking | p = 0.5; 1 or 2 bands, each 1–8 mel bins wide (of 64), set to 0 (= training mean) on the normalised log-mel |

No time masking (it could erase a knock and leave a wrong label).

**Unchanged from Phase 1:** data, splits, speakers, speech mixing (p_mixed 0.75, TSR U(−5, 15) dB, 10 % speech-only
negatives), features and normalisation, the four architectures and their initialisation (parameter counts
P 51,011 · G 48,803 · L 51,795 · M 52,691), loss (weighted BCE, pos_weight 49), batch 32, threshold rule,
2 s alert window, the "supported" rule. Model init uses the same seed as Phase 1, so each Phase 2 run starts from
the same weights as the Phase 1 run with that seed.

**Runs:** models M, L, P, G × R1, R2 × seeds 2026–2030 = **40 runs** (measured ≈ 2¼ h). Speech training (S) only.
Names `M-S-R2_seed2026` etc. Queue order: seed by seed, G last; if time runs out, G is dropped first, never L or M.

## 3. Freeze and test discipline
1. This plan is committed before training.
2. Train R1 and R2 (`08_phase2_train.ipynb`).
3. Thresholds: one per run and sound, **maximum F1 on all validation clips** (Phase 1 rule), computed on the
   final-epoch validation scores; committed with SHA-256 of each `final.pt` (the **Phase 2 freeze**).
4. Test **once**; no change afterwards.

## 4. Tests
* **Second use (declared):** the Phase 1 test set (ESC-50 fold 5 + test speakers, same 2,200 items) and the
  MUSAN speech test. Phase 2 ideas came from studying Phase 1 results, so these are not untouched tests.
* **Fresh:** real-room recordings made by us on 2026-12-03, before any model is run on them. About 40 phone clips,
  5–15 s, people talking in the room: ~10 door knocks, ~10 alarms (phone/clock), ~6 baby cries (a video played on a
  speaker is allowed and reported), ~14 talking only. Labels in `splits/realroom_manifest.csv`
  (`filename, label, onset_s, room, distance_m, notes`), written and committed before any model sees the clips.
  Audio (in `Dataset/4 - Real Room/`) → mono, resampled to 16 kHz, then scaled to an active level of −25 dBFS
  (the level of the training speech-only clips), because phone recording levels are arbitrary. *(Added before the
  Phase 2 freeze and before any recording was made.)*
  Evaluation = **streaming** (2 s window, each run's frozen thresholds; Phase 1 runs use Phase 1 thresholds):
  a target clip is **detected** if the correct sound's alert fires at or after `onset_s`; a talking-only clip has a
  **false alert** if any of the three alerts fires. Phase 1 (P-S, G-S, L-S, M-S), R1 and R2 models are all run.
  Reported as counts (e.g. 7/10), mean over seeds; no AP and no "per hour" figure (set too small).

## 5. Questions and verdict rule
Paired by seed (same seed, same model). **Supported** only if all 5 seeds have the same sign **and** |mean| > std
(Phase 1 rule). Because Phase 1 and Phase 2 training differ, this is read as "consistent across seeds", not a
strict paired test.

| | Question | Measure (test set, second use) |
|---|---|---|
| Q1 | Does R1 beat Phase 1? | R1 − Phase 1 macro-AP: overall, 0 dB, −5 dB, per model |
| Q2 | Does R2 beat R1? | R2 − R1, same measures |
| Q3 | Does M beat L now? (H2 again) | M − L under R1 and under R2: clean, 0 dB, −5 dB |
| Q4 | Does Mamba now use Δ? | Δ variation (below), M: Phase 1 vs R1 vs R2 |
| Q5 | Does it work in a real room? | detected counts and false-alert counts (fresh set) |

**Δ variation (Q4), defined now:** for each M model, on the validation items, record Δ (B, T, E); per item and
channel compute std over time / mean over time; average over channels and items. Report mean ± std over seeds.
Optionally repeat the Phase 1 Δ intervention ("mean") on the R1/R2 M models.

## 6. Go / no-go
Thursday 2026-12-03 at 12:00 (may slip to ~13:00): if the freeze, the test and the tables exist, two slides are added
("What we changed and why", "Did it help?"). Otherwise Phase 1 is presented and Phase 2 is described as in progress.
Whatever the outcome, both "improved" and "no improvement" are reported as they are.
