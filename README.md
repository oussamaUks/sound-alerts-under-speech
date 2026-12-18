# Do Small Sound-Alert Detectors Need Selective Memory?

**Household sounds under overlapping speech**
CSC5354 Neural Networks, Al Akhawayn University in Ifrane
Mohammed Amine Rourrou and Oussama Oukkassou

Deaf and hard-of-hearing people can miss important sounds at home, especially when someone is talking. This project detects three sounds under speech: a **door knock**, a **crying baby** and a **clock alarm**. It compares four small causal models, which share the same CNN and differ only in their memory block.

| Model | Memory block | Parameters |
|---|---|---|
| P | None (per-frame MLP) | 51,011 |
| G | GRU | 48,803 |
| L | State-space model, fixed Δ, B, C | 51,795 |
| M | Mamba, Δ, B, C computed from each frame | 52,691 |

The full report is in [docs/paper/Final_Paper.pdf](docs/paper/Final_Paper.pdf).

## Main results

Test macro-AP, mean over 5 seeds. S = trained with speech, O = trained on clean clips only. At −5 dB, the speech is louder than the target.

| Model | Clean | 0 dB | −5 dB | All levels |
|---|---|---|---|---|
| P-S | 0.616 | 0.493 | 0.436 | 0.526 |
| G-S | 0.680 | 0.554 | 0.499 | 0.594 |
| L-S | 0.679 | 0.555 | 0.483 | 0.587 |
| M-S | 0.693 | 0.560 | 0.490 | 0.596 |
| P-O | 0.662 | 0.446 | 0.389 | 0.516 |
| M-O | 0.769 | 0.445 | 0.377 | 0.533 |

- Memory improved the average score under speech, but not in every seed.
- Mamba was not better than the plain state-space model.
- Training with speech clearly helped Mamba at −5 dB.

There are only 8 test clips per sound, so these conclusions are limited.

## Folders

| Path | Content |
|---|---|
| `notebooks/` | The experiment, in order, from data to extra tests |
| `src/` | Shared code: data, features, models, training, analysis |
| `splits/` | Data partitions and fixed evaluation sets (CSV) |
| `stats/` | Feature normalization statistics |
| `results/` | Saved tables: runs, analysis, frozen thresholds, test, extra tests |
| `docs/` | Paper and explanatory documents |
| `ANALYSIS_PLAN.md` | Hypotheses and rules, fixed before the test |

## Notebooks

| Notebook | Purpose |
|---|---|
| `01_data` | Splits, mixing with speech, features, validation set |
| `02_models` | Builds the four models; causality and overfit checks |
| `03_train` | First training runs with one seed |
| `03c_train_5seeds` | Final 30 runs (6 conditions × 5 seeds) |
| `04_analysis` | Validation results and streaming scenes |
| `05_freeze` | Fixes the checkpoints and thresholds before the test |
| `06_test` | Final test, run only once |
| `07_extra_tests` | New type of speech (MUSAN) and Δ intervention |

`06_test` refuses to run again if `results/test/DONE.json` exists.

## Setup

1. Use Python 3.11 and install the packages: `pip install -r requirements.txt`.
2. Download the data, which are not included here, and place them in `Dataset/` as described in `src/config.py`:
   [ESC-50](https://github.com/karolpiczak/ESC-50), [LibriSpeech](https://www.openslr.org/12) (dev-clean and test-clean) and [MUSAN](https://www.openslr.org/17) (`speech/us-gov`).
3. In `src/config.py`, set `OUT` to a folder for the large files (features, checkpoints, figures).
4. Open the project folder in VS Code and run the notebooks in order. With another Jupyter client, first add the project folder to `PYTHONPATH`, so that `src` can be imported.

Audio files and trained checkpoints are not stored in this repository.

## Use of generative AI

Claude (Anthropic) helped with the writing, figures, experiment planning, code and checking of this project, and Canva AI was used to edit the presentation. The authors ran the training and test notebooks and take full responsibility for the content.
