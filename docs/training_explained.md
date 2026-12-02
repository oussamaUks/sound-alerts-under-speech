# Training and first results: what we did (Step 10)

> **For the assistant reading this:** I am a student on this project. Please use this file to explain to me,
> in simple words and step by step, what we did in training and what the results mean. Use the numbers below
> exactly as they are (they come from the saved files listed at the end). Every result is **preliminary,
> validation, one seed**: please don't let me draw final conclusions from it.

---

## 1. The project in one paragraph

We are building a **sound alert system for deaf and hard-of-hearing people**. It listens to the home and
detects 3 target sounds: **door knock**, **crying baby** and **clock alarm**. The hard part is that homes are
noisy with **speech** (TV, conversation). So we mix the target sounds with speech at different loudness
ratios and test whether different neural network "memory" designs handle speech better.

**TSR (target-to-speech ratio)** measures how loud the target is compared with the speech:
+10 dB means the target is much louder (easy), 0 dB means equally loud, −5 dB means the speech is louder (hardest).

---

## 2. What was prepared before training (Steps 1–9)

| Step | What | Result |
|---|---|---|
| 1 | Environment: Python 3.11, PyTorch 2.7.1 (CUDA 11.8), laptop GPU RTX 3050 | ✔ `device: cuda` |
| 2 | Data: ESC-50 (2,000 clips, 50 sound classes), LibriSpeech dev-clean + test-clean (speech), MUSAN (kept for the end) | ✔ all present |
| 3 | ESC-50 split: folds 1–3 train, fold 4 validation, fold 5 test; 2 validation clips removed because they came from the same recording as test clips (to avoid a leak) | ✔ 1,200 / 398 / 400 clips; 24 / 8 / 8 positives per target (7 alarms in validation) |
| 4 | Speech split: 30 training speakers, 10 validation speakers (dev-clean, gender-balanced), 40 test speakers (test-clean); no speaker in two parts | ✔ 30 / 10 / 40 |
| 5 | Mixing: speech volume set so the TSR is exact, measured only on the "active" (non-silent) parts of the sound | ✔ TSR error ≈ 0 dB |
| 6 | Features: each 5 s clip becomes a 64 × 251 log-mel "picture"; normalised with training-set statistics only; causal (each frame uses only past audio) | ✔ shape (1, 1, 64, 251) |
| 7 | Fixed validation set: 398 clips × 5 conditions (clean, +10, +5, 0, −5 dB) + 200 speech-only = **2,190 items**, same for every model | ✔ 2,190 |
| 8 | Models: shared causal CNN + one of 4 memory blocks (P, G, L, M), ~49–53k parameters each | ✔ all causal, 62 output frames |
| 9 | Overfit test: each model memorises 16 clips (a bug check, not a performance measure) | ✔ all four OK |

---

## 3. The models

All models have the **same "ears"** (a causal CNN, 23,520 parameters) that turns 5 s of sound into
**62 snapshots, one every 80 ms**. They differ only in the **memory block**, which connects the snapshots over time:

| Model | Memory | Simple idea | Parameters |
|---|---|---|---|
| **P** | none | judges each 80 ms snapshot alone | 51,011 |
| **G** | GRU | learned notebook, updated each snapshot | 48,803 (not trained yet) |
| **L** | SSM, fixed Δ, B, C | memory that fades at a fixed speed, whatever it hears | 51,795 |
| **M** | Mamba (selective SSM) | memory whose fading speed (Δ) depends on what it hears | 52,691 |

**L and M are identical except for one thing:** in M, Δ, B and C are computed from each snapshot ("selection");
in L they are fixed learned constants. Comparing M with L tests whether selection helps (hypothesis **H2**,
the key question of the project).

At the end, each snapshot gets 3 scores (knock, baby, alarm), and a **log-mean-exp** over the 62 snapshots
gives one score per target for the whole clip.

---

## 4. How training works

**Two ways of training:**
- **S (with speech):** every epoch, each of the 1,200 training clips has a 75 % chance of being mixed with a
  random training speaker at a random TSR between −5 and +15 dB (otherwise it stays clean), plus 120
  speech-only clips labelled "no target". **New mixtures every epoch.** That makes 1,320 items per epoch, about 40,000
  different examples over a run.
- **O (only clean):** the 1,200 clean clips only, no speech at all.

**Training data overall:** 1,200 ESC-50 clips (only **72 are targets**: 24 per target) + 243 minutes of speech
from 30 speakers. Validation and test data are never used for learning.

**Settings:** Adam optimiser, learning rate 0.001, batch 32 (42 batches per epoch), up to 60 epochs,
loss = binary cross-entropy with **pos_weight 49** (missing a target costs 49× more, because targets are
only 1 in 50 clips).

**Each epoch:**
1. Make fresh training data (new mixtures).
2. Train batch by batch: audio → log-mel (on GPU) → model → 3 scores → loss → update weights.
3. "Exam": score the 2,190 fixed validation items and compute **AP** (average precision) per target and condition.
   **val mean AP** = average over the 3 targets and the 5 conditions.
4. If val mean AP is the best so far, save the model. If there is no improvement for **10 epochs**, stop (early stopping).

**Runs trained (seed 2026):** P-S, L-S, M-S, P-O, M-O. (G-S and seeds 2027/2028 come later in Step 14.)

**Why it was fast** (about 12 minutes for all 5 runs): small data, small models (~50k parameters), audio loaded
into memory once (cache), features computed on the GPU, and early stopping.

---

## 5. Results (preliminary, validation, seed 2026)

### 5.1 Overview

| Run | Best epoch / epochs run | Time | **val mean AP** |
|---|---|---|---|
| **M-S** | 22 / 32 | 2.9 min | **0.742** |
| P-S | 33 / 43 | 1.8 min | 0.725 |
| L-S | 24 / 34 | 4.0 min | 0.709 |
| P-O | 14 / 24 | 0.5 min | 0.705 |
| M-O | 30 / 40 | 3.0 min | 0.635 |

For scale: a model guessing at random would get AP ≈ 0.02 (only 7–8 of 398 clips per condition are each target).
So all models clearly learned something.

### 5.2 Macro-AP (mean over the 3 targets) per condition

| Run | clean | +10 dB | +5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| P-S | 0.789 | 0.786 | 0.756 | 0.679 | 0.617 |
| L-S | 0.758 | 0.730 | 0.719 | **0.708** | **0.628** |
| M-S | **0.842** | **0.820** | 0.750 | 0.692 | 0.605 |
| P-O | 0.777 | 0.719 | 0.726 | 0.681 | 0.623 |
| M-O | 0.742 | 0.694 | 0.644 | 0.570 | 0.528 |

### 5.3 AP per target (best epoch)

**Door knock**
| Run | clean | +10 | +5 | 0 | −5 |
|---|---|---|---|---|---|
| P-S | 0.74 | 0.66 | 0.58 | 0.44 | 0.39 |
| L-S | 0.76 | 0.76 | 0.74 | 0.70 | 0.55 |
| M-S | 0.90 | 0.89 | 0.80 | 0.65 | 0.44 |
| P-O | 0.88 | 0.70 | 0.73 | 0.72 | 0.68 |
| M-O | 0.92 | 0.79 | 0.70 | 0.49 | 0.42 |

**Crying baby**
| Run | clean | +10 | +5 | 0 | −5 |
|---|---|---|---|---|---|
| P-S | 0.68 | 0.71 | 0.72 | 0.64 | 0.53 |
| L-S | 0.58 | 0.45 | 0.44 | 0.42 | 0.34 |
| M-S | 0.62 | 0.60 | 0.48 | 0.47 | 0.43 |
| P-O | 0.79 | 0.69 | 0.66 | 0.54 | 0.42 |
| M-O | 0.48 | 0.33 | 0.27 | 0.24 | 0.22 |

**Clock alarm**
| Run | clean | +10 | +5 | 0 | −5 |
|---|---|---|---|---|---|
| P-S | 0.95 | 0.98 | 0.97 | 0.96 | 0.94 |
| L-S | 0.94 | 0.98 | 0.98 | 1.00 | 1.00 |
| M-S | 1.00 | 0.97 | 0.97 | 0.96 | 0.95 |
| P-O | 0.66 | 0.78 | 0.79 | 0.79 | 0.77 |
| M-O | 0.83 | 0.96 | 0.96 | 0.98 | 0.95 |

### 5.4 Training curves (`training_curves_seed2026.png`)

- **Training loss falls** for every run (from about 1.0 to about 0.2). M-O goes almost to 0 (about 0.02), so it **memorises**
  its clean training clips.
- **Validation mean AP rises** from about 0.12 to about 0.7 in 15–25 epochs, then flattens.
- The validation curves are **very jumpy**: val mean AP often moves by **±0.05 to 0.15 from one epoch to the next**
  (for example P-O drops from about 0.65 to 0.42 and back in two epochs).

✔ Step 10 check passed: loss falls and validation mean AP rises.

---

## 6. What we can and cannot say yet

**Fairly solid observations:**
1. **The whole pipeline works.** All 5 runs learn, early stopping works, and results are saved.
2. **Speech makes the task harder:** for most runs AP falls from clean to −5 dB (e.g. M-S 0.84 → 0.61).
3. **The alarm is easy** (AP about 0.95–1.0 for S models). **The crying baby is the hardest** target.
4. **M-O (selective model trained only on clean audio) is the weakest run** (0.635) and falls fastest with speech
   (0.74 clean → 0.53 at −5 dB). Its training loss went to about 0, so it memorised the clean clips. This fits **H5**
   (training with speech helps), but only for M. P-O did almost as well as P-S (0.705 vs 0.725).

**Not yet clear, so don't conclude anything:**
- **M-S has the best overall score (0.742)**, but the gaps between M-S, P-S, L-S and P-O (0.705–0.742) are **smaller
  than the epoch-to-epoch jumps** in the curves. With one seed, these differences could be luck.
- **H2 (M beats L under speech, but not on clean audio) is *not* supported so far. The pattern is the reverse:**
  M-S is clearly better than L-S on **clean** and +10 dB (0.84 vs 0.76), while L-S is slightly better at **0 and −5 dB**
  (0.71 vs 0.69, 0.63 vs 0.61). The −5 dB gaps are tiny, though.
- **H1 (memory beats P under speech) is not visible either:** P-S is as good as L-S and M-S at −5 dB.
- Individual target numbers are based on only **7–8 positive clips**, so one clip more or less moves AP a lot.
  For example P-O keeps a knock AP of 0.68 at −5 dB while M-S drops to 0.44, but that could be just 1–2 clips.

**Why these numbers are optimistic and noisy:**
- The **same validation set** was used both to pick the best epoch and to report the score, so the reported AP is a
  little too high. That's normal for preliminary numbers; the real check is the frozen test (Step 16).
- **One seed only.** Seeds 2027 and 2028 (Step 14) will show how much results move by chance. A hypothesis counts as
  "supported" only if the gap is **bigger than the spread across seeds**.
- **False alerts on speech-only clips** and on look-alike sounds have not been measured yet (Step 11). That's where
  H5 (O models raising more false alerts on speech) is really tested.

**Label for the presentation:** every number above is **"preliminary, validation, seed 2026"**.

---

## 7. What comes next

- **Step 11:** the main figure (macro-AP vs TSR, one line per model), thresholds per target chosen on validation,
  false alerts on speech-only clips and on look-alike sounds (creak, footsteps, cat, laughing, clock tick).
- **Step 12:** streaming scenes (10 s of speech with a target inserted), alert delay, and how Δ in M behaves over time.
- **Step 13:** presentation on Friday 4 Dec.
- **Step 14:** all 30 runs (6 conditions × 5 seeds, notebook 03c_train_5seeds) to measure the spread across seeds.

---

## 8. Where every number comes from

| Item | File |
|---|---|
| Per-run summary (best epoch, AP per target and condition) | `results/runs/<run>_seed2026/summary.json` |
| Per-epoch log (loss, val mean AP, AP per condition, time) | `results/runs/<run>_seed2026/log.csv` |
| Best model checkpoint and validation scores | `C:\nnproj_outputs\runs\<run>_seed2026\best.pt`, `val_scores.npy` |
| Training curves figure | `C:\nnproj_outputs\figures\training_curves_seed2026.png` |
| Training code | `src/train.py`; notebook `03_train.ipynb` |
| Models | `src/models.py`; notebook `02_models.ipynb` |
| Data, mixing, features, validation set | `src/data.py`, `src/features.py`; notebook `01_data.ipynb` |
