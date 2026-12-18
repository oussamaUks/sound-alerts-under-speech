# Do Small Sound-Alert Detectors Need Selective Memory?

**Detecting household sounds under overlapping speech**

Mohammed Amine Rourrou and Oussama Oukkassou
Supervisor: Asmaa Mourhir
CSC5354 Neural Networks, Al Akhawayn University in Ifrane

📄 [Read the paper (PDF)](docs/paper/Final_Paper.pdf) · 🔊 [Dataset](#dataset) · ⚙️ [Setup](#setup)

---

## Overview

Deaf and hard-of-hearing people can miss important sounds at home, especially when someone is talking. This project detects three of them under speech: a **door knock**, a **crying baby** and a **clock alarm**.

The detectors are small (about 50,000 parameters) and **causal**, which means that they use only past and present audio. They share the same CNN; only the memory block after it changes. We can therefore ask two questions:

1. Does memory help a small detector under speech?
2. Does the *selective* memory of Mamba add anything to a plain state-space model?

**Short answer:** memory helped on average, but not in every seed. Mamba was not better than the plain state-space model.

## Data and mixing

ESC-50 sounds are mixed with LibriSpeech speech at several target-to-speech ratios (TSR). At 0 dB, both are equally loud; at −5 dB, the speech is louder.

![ESC-50 clips are mixed with LibriSpeech speech at five levels, then used in 10-second streaming scenes](docs/images/1_data.png)

## Model

![A mixture goes through a feature encoder, one of four memory blocks (P, G, L or M), and a frame head that gives clip and streaming scores](docs/images/2_model.png)

| Model | Memory block | Parameters |
|---|---|---|
| **P** | None (the same small network on each frame) | 51,011 |
| **G** | GRU | 48,803 |
| **L** | Plain state-space model, with the same Δ, B and C at every frame | 51,795 |
| **M** | Mamba, with Δ, B and C computed from each frame | 52,691 |

## Protocol

The hypotheses, thresholds and 30 trained models were fixed before the test, which was run only once. The rules are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

![Six steps: train, validate, freeze, test once, measure and decide, followed by hypotheses H1 to H5](docs/images/3_protocol.png)

## Results

Macro average precision (AP) on the test set, mean over 5 seeds. **S** models were trained with speech, and **O** models on clean clips only.

| Model | Clean | +10 dB | +5 dB | 0 dB | −5 dB | All levels |
|---|---|---|---|---|---|---|
| P-S | 0.616 | 0.562 | 0.525 | 0.493 | 0.436 | 0.526 |
| G-S | 0.680 | 0.634 | 0.605 | 0.554 | **0.499** | 0.594 |
| L-S | 0.679 | 0.628 | 0.588 | 0.555 | 0.483 | 0.587 |
| M-S | 0.693 | 0.633 | 0.604 | **0.560** | 0.490 | **0.596** |
| P-O | 0.662 | 0.573 | 0.508 | 0.446 | 0.389 | 0.516 |
| M-O | **0.769** | 0.577 | 0.494 | 0.445 | 0.377 | 0.533 |

Bold: highest mean among clean, 0 dB, −5 dB and all levels.

<p align="center"><img src="docs/images/4_results.png" width="560" alt="Test macro-AP falls for every model as speech gets louder; the speech-trained memory models stay above P-S on average"></p>

| Hypothesis | Verdict |
|---|---|
| H1: memory beats P under speech | Not supported (better on average, but one seed disagrees each time) |
| H2: Mamba beats the plain state-space model under speech | Not supported |
| H3: alerts arrive within about 1 s | Supported (median 0.85 s for detected sounds, M-S at 0 dB) |
| H4: Δ is higher on targets than on speech | Not supported |
| H5: training with speech helps | Partly supported (clear for Mamba at −5 dB) |

**Limits.** There are only 8 test clips per sound, the mixtures are artificial, and no deaf or hard-of-hearing person took part. The detectors are not ready for daily use.

## Repository structure

```
├── notebooks/          The experiment, step by step
├── src/                Shared code: data, features, models, training, analysis
├── splits/             Data partitions and fixed evaluation sets
├── stats/              Feature normalization statistics
├── results/            Saved tables: runs, analysis, frozen thresholds, test, extra tests
├── docs/
│   ├── paper/          Final paper (PDF and Word)
│   ├── explainer/      Longer explanation of the project (LaTeX)
│   └── images/         Diagrams used in this README
├── ANALYSIS_PLAN.md    Hypotheses and rules, fixed before the test
└── requirements.txt    Python packages
```

| Notebook | Purpose |
|---|---|
| [01_data](notebooks/01_data.ipynb) | Splits, mixing with speech, features, validation set |
| [02_models](notebooks/02_models.ipynb) | Builds the four models; causality and overfit checks |
| [03_train](notebooks/03_train.ipynb) | First training runs, with one seed |
| [03c_train_5seeds](notebooks/03c_train_5seeds.ipynb) | Final 30 runs (6 conditions × 5 seeds) |
| [04_analysis](notebooks/04_analysis.ipynb) | Validation results and streaming scenes |
| [05_freeze](notebooks/05_freeze.ipynb) | Fixes the models and thresholds before the test |
| [06_test](notebooks/06_test.ipynb) | Final test, run only once |
| [07_extra_tests](notebooks/07_extra_tests.ipynb) | New type of speech (MUSAN) and Δ intervention |

## Dataset

The audio is too large for GitHub. Download the folder here:

**➡️ [Dataset on OneDrive](https://alakhawayn365-my.sharepoint.com/:f:/g/personal/o_oukkassou_aui_ma/IgDdAE424m3KT7I0fydt0-bwAQS2dU9ymony2tLrYD74vf8?e=5KlDPr)**

Then place it in the project folder with this layout:

```
Dataset/
├── 1 - Musan Speech/                                   speech-us-gov-*.wav
├── 2 - LibriSpeech/
│   ├── dev-clean/LibriSpeech/dev-clean/
│   └── test-clean/LibriSpeech/test-clean/
└── 3 - ESC50 Dataset/ESC-50-master/ESC-50-master/      audio/ and meta/esc50.csv
```

The original sources are [ESC-50](https://github.com/karolpiczak/ESC-50), [LibriSpeech](https://www.openslr.org/12) (dev-clean and test-clean) and [MUSAN](https://www.openslr.org/17) (`speech/us-gov`). Please follow their licenses.

## Setup

1. Install Python 3.11, then the packages:
   ```
   pip install -r requirements.txt
   ```
2. Download the dataset as explained above.
3. In [src/config.py](src/config.py), set `OUT` to a folder for the large files (features, trained models, figures).
4. Open the project folder in VS Code and run the notebooks in order. With another Jupyter client, first add the project folder to `PYTHONPATH`, so that `src` can be imported.

Trained models are not included; `03c_train_5seeds` trains them again in about 70 minutes on our GPU. However, retraining does not give exactly the same models. For this reason, `06_test` accepts only the original frozen models, and it does not run again while `results/test/DONE.json` exists.

## Use of generative AI

Claude (Anthropic) helped with the writing, figures, experiment planning, code and checking of this project, and Canva AI was used to edit the presentation. The authors ran the training and test notebooks and take full responsibility for the content.
