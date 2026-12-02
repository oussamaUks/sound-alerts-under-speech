# Analysis plan (frozen before the test set is used)

**Status: FROZEN (Step 15, 2026-12-02).** Committed to Git together with `results/frozen/thresholds.json` before the
test set was used. Nothing in this file changes after the freeze commit, and the test is run exactly once (Step 16).

Decisions taken at the freeze (on validation only): thresholds = **max F1** rule (§3); streaming window = **2 s** (§4),
chosen from the 1 s / 2 s / 5 s comparison in `04_analysis.ipynb` section 12b.

---

## 1. Data used for the test

- **Clips:** ESC-50 **fold 5** (400 clips; 8 knocks, 8 babies, 8 alarms). Never used for training, model selection
  or thresholds. No fold-5 source recording appears in any other partition (checked in Step 3).
- **Speech:** LibriSpeech **test-clean**, all 40 speakers (20 F / 20 M). No speaker overlaps with training or validation.
- **Fixed test set:** built exactly like the validation set (Step 7) with `build_eval_set(..., partition="test")`:
  every test clip at **clean, +10, +5, 0, −5 dB** with one speech segment per clip reused at every TSR (paired),
  plus **200 speech-only** clips. 400 × 5 + 200 = **2,200 items**. Per-item seeds are derived from
  `Config.SEED` and differ from the validation seeds.
- **Extra test (Step 17):** MUSAN `speech/us-gov` as a new type of speech, test clips only, same five conditions.

## 2. Models evaluated

- 6 conditions × 5 seeds = 30 checkpoints: **P-S, G-S, L-S, M-S, P-O, M-O**, seeds **2026–2030**.
- For each run, the checkpoint is the **best epoch on validation mean AP** (`best.pt`), chosen during training.
  All 30 were trained in `03c_train_5seeds.ipynb`; the SHA-256 of every `best.pt` is recorded in
  `results/frozen/thresholds.json`, and the test checks it before evaluating.
- Training settings: `TRAIN_CFG` in `src/train.py` (Adam, lr 0.001, batch 32, ≤ 60 epochs, patience 10, pos_weight 49;
  S = 75 % mixed at TSR ~ U(−5, +15) dB + 25 % clean + 10 % speech-only; O = clean only).

## 3. Thresholds (frozen)

- One threshold **per run and per target** (30 runs × 3 targets), chosen on the **fixed validation set**:
  the clip-score threshold that **maximises F1 over all validation clips, the 5 conditions pooled**
  (speech-only items not used for choosing).
- Saved in `results/frozen/thresholds.json` (+ `.csv`), computed by `05_freeze.ipynb`, committed before the test.
  (Decided: this rule, not a false-alert budget.)

## 4. Metrics

**Primary**
- **AP per target and condition** on the test clips of that condition (400 clips; 8 positives per target).
- **Macro-AP** = mean of the 3 target APs. Main figure: macro-AP vs TSR, one line per condition, mean ± std over seeds.

**Secondary (at the frozen thresholds)**
- Recall per target and condition; false-alert rate on non-target clips.
- **False alerts on speech only**: share of the 200 speech-only clips with any alert, and alerts per hour of speech.
- **False alerts on look-alikes**: door_wood_creaks, footsteps, cat, laughing, clock_tick (all 5 conditions).

**Streaming (H3, H4)**
- 10 s scenes: test-clean speech with one test target clip inserted at a random time in [2, 5] s, TSR +10, 0, −5 dB,
  2 draws per clip (same speech and onset for the 3 TSRs), plus 100 speech-only scenes.
- Streaming score = log-mean-exp of frame logits over the **last 2 s** (25 output frames of 80 ms,
  `windowed_lme(..., W=25)`); an alert fires when it crosses the frozen threshold. (Decided at the freeze; on validation
  2 s detected more and faster than 5 s with a similar false-alert rate, and fewer false alerts than 1 s.)
- Onset = insertion time + first active frame of the clip (within 20 dB of its loudest 20 ms frame).
  Delay = first correct alert at or after onset − onset. Early false alert = any alert before onset.
- Δ (M only): mean of Δ over channels per frame; compared on target-active frames vs speech-only frames before onset.

## 5. Hypotheses and decision rules

All comparisons are **paired by seed** (A − B for the same seed). A hypothesis is **supported** only if
**all 5 seed differences have the expected sign and |mean difference| > std across seeds**. If the difference is
consistent but in the opposite direction, it is reported as **reversed**. Anything else is **not supported / unclear**.

| | Hypothesis | Test (macro-AP unless stated) |
|---|---|---|
| **H1** | Memory beats P under speech | G-S − P-S, L-S − P-S, M-S − P-S at 0 dB and −5 dB |
| **H2** | M beats L under speech, but not on clean audio | M-S − L-S > 0 at 0 and −5 dB, **and** M-S − L-S at clean not supported |
| **H3** | Alerts fire within about 1 s of onset | median delay ≤ 1 s for M-S at 0 dB (all targets pooled, 5 seeds) |
| **H4** | Δ is higher on target frames than on speech frames | ratio Δ_target / Δ_speech > 1 in all 5 M-S seeds at 0 dB |
| **H5** | S training beats O, and O raises more false alerts on speech | M-S − M-O and P-S − P-O (overall and −5 dB); speech-only false-alert rate O > S |

## 6. Δ intervention (Step 17, M-S only)

- At inference, replace Δ by (a) its **mean over time** for each channel, (b) a **random shuffle over time**.
- Measure the AP drop on clean vs speech conditions. Selection is "used" if the drop at 0/−5 dB is larger than the
  drop on clean, in all 5 seeds.

## 7. Procedure and integrity

1. Finish the 30 runs; compute thresholds on validation; write `results/frozen/thresholds.json`.
2. Commit this file + thresholds to Git (**the freeze commit**). Record the commit hash in the report.
3. Set `RUN_TEST = True`, build the test set, evaluate all 30 checkpoints **once**, save every output to
   `results/test/`, set `RUN_TEST = False`, commit the results. The test is never re-run or used for any choice.
4. All numbers in the report come from saved files; negative results are reported as they are.
5. Known limits to report: only 7–8 positives per target per condition (AP is coarse); ESC-50 clips are not real
   homes; only speech is tested as interference; no evaluation with deaf or hard-of-hearing users; GPU training is
   not bit-exact (retraining the same seed changed validation mean AP by up to ≈ 0.1), so seed-to-seed spread is
   large; 1 of 30 runs (G-S seed 2030) reached the 60-epoch cap (best epoch 51).
