<div align="center">

**SOUND AWARENESS · NEURAL NETWORKS · ACCESSIBILITY**

# Do Small Sound-Alert Detectors<br>Need Selective Memory?

### Detecting household sounds under overlapping speech

How much memory does a small, real-time sound detector need when speech is in the way?

[![Read the paper](https://img.shields.io/badge/READ_THE_PAPER-PDF-6C63FF?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](docs/paper/Final_Paper.pdf)
[![Explore the results](https://img.shields.io/badge/EXPLORE-THE_RESULTS-087E8B?style=for-the-badge)](#5-results)
[![View the notebooks](https://img.shields.io/badge/VIEW-THE_NOTEBOOKS-ED8B00?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks)

**[Mohammed Amine Rourrou](https://github.com/MohammedAmineRourrou) · [Oussama Oukkassou](https://github.com/oussamaUks)**<br>
Supervised by **Asmaa Mourhir**<br>
CSC5354 · Neural Networks · Al Akhawayn University in Ifrane, Morocco

</div>

---

### From sound to alert

```mermaid
flowchart LR
    A["🎙️ Audio mixture<br/>Household sound + speech"] --> B["🧠 Sound detector<br/>Causal CNN + optional memory"]
    B --> C["🔔 Predicted alert<br/>Knock · baby cry · alarm"]
    classDef audio fill:#e8f4ff,stroke:#3282b8,color:#142d4e
    classDef detector fill:#eeeaff,stroke:#6c63ff,color:#30245d
    classDef alert fill:#e4f8f2,stroke:#078a70,color:#12493d
    class A audio
    class B detector
    class C alert
```

> **The finding:** Memory helped on average, but not consistently across all training runs. Mamba's selective memory did not outperform a plain state-space model in this setting.

---

## Contents

1. [Introduction](#1-introduction)
2. [Data and mixing](#2-data-and-mixing)
3. [Models](#3-models)
4. [Test protocol](#4-test-protocol)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Repository structure](#7-repository-structure)
8. [Documentation](#8-documentation)
9. [Dataset](#9-dataset)
10. [How to run the project](#10-how-to-run-the-project)
11. [Use of generative AI](#11-use-of-generative-ai)

## 1. Introduction

Deaf and hard-of-hearing people can miss important sounds at home. For this reason, sound-awareness systems listen for these sounds and show an alert. However, a real home is rarely quiet: people talk, and their speech often covers the sound that matters.

This project therefore studies the detection of three sounds under speech: a **door knock**, a **crying baby** and a **clock alarm**. Since such a system should run on a home device, our detectors are small, with about 50,000 parameters. In addition, they are **causal**, which means that they use only past and present audio, because a live system cannot wait for the future.

A sound is often easier to recognize when the model remembers what it has just heard. For example, several hits in a row suggest knocking. This leads to two questions:

- Does memory help a small detector under speech?
- Does the *selective* memory of Mamba add anything to a plain state-space model?

**In short,** memory helped on average, but not in every training run. In contrast, Mamba was not better than the plain state-space model.

## 2. Data and mixing

The household sounds come from **ESC-50**, whereas the speech comes from **LibriSpeech**. We mix them at a chosen **target-to-speech ratio (TSR)**, which compares the loudness of the target with that of the speech. At +10 dB, the target is clearly louder. At 0 dB, both are equally loud, while at −5 dB the speech is louder, so the task becomes harder.

![ESC-50 clips are mixed with LibriSpeech speech at five levels, then used in 10-second streaming scenes](docs/images/1_data.png)

To keep the evaluation fair, no speaker appears in more than one partition. Moreover, each test clip keeps the same speech at every level; as a result, only the loudness changes. Finally, we also build 10-second scenes, because they are closer to live use than separate clips.

## 3. Models

All the detectors follow the same steps. First, the audio becomes a spectrogram, which shows how its frequencies change over time. Next, a causal CNN extracts local patterns, such as the sudden start of a knock. A memory block then combines these patterns with what came before. Finally, a linear layer gives one score for each of the three sounds.

![A mixture goes through a feature encoder, one of four memory blocks (P, G, L or M), and a frame head that gives clip and streaming scores](docs/images/2_model.png)

Only the memory block changes from one model to another. Consequently, a difference in the results can be linked to the memory itself.

| Model | Memory block | How it remembers | Parameters |
|---|---|---|---|
| **P** | Per-frame network | It does not; it is our baseline | 51,011 |
| **G** | GRU | Gates decide what to keep and what to update | 48,803 |
| **L** | Plain state-space model | The same memory rule (Δ, B, C) is used at every frame | 51,795 |
| **M** | Mamba | The memory rule is computed from each frame (*selection*) | 52,691 |

L and M are almost identical, except for selection. Therefore, comparing them shows whether selection is useful.

We also compare two ways of training. **S** models hear clips mixed with speech, whereas **O** models hear only clean clips. For instance, M-S is Mamba trained with speech.

## 4. Test protocol

Results can be misleading if choices are changed after seeing the test. To avoid this, we fixed the hypotheses, the thresholds and the 30 trained models **before** the test, and then ran it only once. The complete rules are in the [frozen analysis plan](https://github.com/oussamaUks/sound-alerts-under-speech/blob/d9eba2c/ANALYSIS_PLAN.md). The commit that fixed them (`d9eba2c`) can be checked in the original Git history, which is kept under the tag [`original-history`](https://github.com/oussamaUks/sound-alerts-under-speech/commits/original-history).

![Six steps: train, validate, freeze, test once, measure and decide, followed by hypotheses H1 to H5](docs/images/3_protocol.png)

Furthermore, training depends partly on chance. Each model was thus trained five times, with five random seeds. A hypothesis is called *supported* only if all five seeds agree and the mean difference is larger than its standard deviation.

## 5. Results

### 5.1 Detection under speech

The table gives the macro average precision (macro-AP) on the test set, as a mean over five seeds. A higher value is better, and 1 is perfect.

| Model | Clean | +10 dB | +5 dB | 0 dB | −5 dB | All levels |
|---|---|---|---|---|---|---|
| P-S | 0.616 | 0.562 | 0.525 | 0.493 | 0.436 | 0.526 |
| G-S | 0.680 | **0.634** | **0.605** | 0.554 | **0.499** | 0.594 |
| L-S | 0.679 | 0.628 | 0.588 | 0.555 | 0.483 | 0.587 |
| M-S | 0.693 | 0.633 | 0.604 | **0.560** | 0.490 | **0.596** |
| P-O | 0.662 | 0.573 | 0.508 | 0.446 | 0.389 | 0.516 |
| M-O | **0.769** | 0.577 | 0.494 | 0.445 | 0.377 | 0.533 |

*Bold: highest mean in each column.*

<p align="center"><img src="docs/images/4_results.png" width="560" alt="Test macro-AP falls for every model as speech gets louder; the speech-trained memory models stay above P-S on average"></p>

As expected, every model becomes weaker as the speech gets louder. Among the models trained with speech, the three memory models (G-S, L-S and M-S) are almost equal, and they stay above P-S on average. On the other hand, M-O is the best model on clean clips but the weakest at −5 dB, because it never heard speech during training.

### 5.2 Hypotheses

| Hypothesis | Verdict | Reason |
|---|---|---|
| **H1:** memory beats P under speech | Not supported | Better on average, but one seed disagrees each time |
| **H2:** Mamba beats the plain state-space model under speech | Not supported | The difference is close to zero and changes sign |
| **H3:** alerts arrive within about 1 s | Supported | Median delay of 0.85 s for M-S at 0 dB |
| **H4:** Δ is higher on targets than on speech | Not supported | Δ is almost the same on both |
| **H5:** training with speech helps | Partly supported | Clear for Mamba at −5 dB, but not in the other checks |

"Not supported" does not mean that memory is useless. Rather, it means that our evidence is not consistent enough. Likewise, the delay in H3 covers only the sounds that were detected: M-S detected 53 % of the targets at 0 dB.

### 5.3 What we learned

For a small detector, training with speech is a good choice when speech is expected. A simple memory block is also a reasonable first choice, although our results do not prove that it is better than no memory. By contrast, we found no benefit from the more complex selection of Mamba in this setting.

## 6. Limitations

These conclusions should be read with care. First, there are only 8 test clips per sound, so a single clip can change the score. Second, the mixtures are artificial and do not replace recordings from real homes. In addition, no deaf or hard-of-hearing person took part in the study. Detection is still too low and false alerts are too frequent; consequently, the detectors are not ready for daily use.

## 7. Repository structure

The project is organized so that each folder has one role:

```
├── notebooks/          The experiment, step by step
├── src/                Shared code: data, features, models, training, analysis
├── splits/             Data partitions and fixed evaluation sets
├── stats/              Feature normalization statistics
├── results/            Saved tables: runs, analysis, frozen thresholds, test, extra tests
├── docs/
│   ├── images/         Diagrams used in this README
│   └── paper/          Final paper (PDF and Word)
└── requirements.txt    Python packages
```

The notebooks follow the order of the experiment, so it is best to read them from 01 to 07:

| Notebook | Purpose |
|---|---|
| [01_data](notebooks/01_data.ipynb) | Prepares the splits, the mixtures, the features and the validation set |
| [02_models](notebooks/02_models.ipynb) | Builds the four models and checks that they are causal and able to learn |
| [03_train](notebooks/03_train.ipynb) | Runs the first trainings with one seed |
| [03c_train_5seeds](notebooks/03c_train_5seeds.ipynb) | Trains the final 30 models (6 conditions × 5 seeds) |
| [04_analysis](notebooks/04_analysis.ipynb) | Studies the validation results and the streaming scenes |
| [05_freeze](notebooks/05_freeze.ipynb) | Fixes the models and the thresholds before the test |
| [06_test](notebooks/06_test.ipynb) | Runs the final test, only once |
| [07_extra_tests](notebooks/07_extra_tests.ipynb) | Tests a new type of speech (MUSAN) and the role of Δ |

## 8. Documentation

This README gives an overview of the project. For more detail, the following documents are available, depending on what you want to know:

| Document | What it explains |
|---|---|
| [Final paper (PDF)](docs/paper/Final_Paper.pdf) | The complete research paper, including the methods and findings |
| [Frozen analysis plan](https://github.com/oussamaUks/sound-alerts-under-speech/blob/d9eba2c/ANALYSIS_PLAN.md) | The hypotheses, metrics and decision rules, as fixed before the test |
| [Notebooks](notebooks) | Each step of the experiment, with its explanation, code and saved outputs |
| [Result tables](results) | The saved numbers behind the tables and the chart in this README |
| [Diagrams](docs/images) | The data, model and protocol diagrams, as well as the results chart |

To understand the project, we suggest reading this README first and then the analysis plan. After that, the notebooks show how each step was carried out, whereas the result tables allow the numbers to be checked.

## 9. Dataset

The audio files are too large for GitHub; they are therefore shared separately:

**[Download the dataset from OneDrive](https://alakhawayn365-my.sharepoint.com/:f:/g/personal/o_oukkassou_aui_ma/IgDdAE424m3KT7I0fydt0-bwAQS2dU9ymony2tLrYD74vf8?e=5KlDPr)**

After the download, place the files in the project folder with the following layout. Otherwise, the code will not find them.

```
Dataset/
├── 1 - Musan Speech/                                   speech-us-gov-*.wav
├── 2 - LibriSpeech/
│   ├── dev-clean/LibriSpeech/dev-clean/
│   └── test-clean/LibriSpeech/test-clean/
└── 3 - ESC50 Dataset/ESC-50-master/ESC-50-master/      audio/ and meta/esc50.csv
```

Alternatively, the data can be downloaded from the original sources: [ESC-50](https://github.com/karolpiczak/ESC-50), [LibriSpeech](https://www.openslr.org/12) (dev-clean and test-clean) and [MUSAN](https://www.openslr.org/17) (`speech/us-gov`). In both cases, please follow their licenses.

## 10. How to run the project

1. First, install Python 3.11 and the packages:
   ```
   pip install -r requirements.txt
   ```
2. Next, download the dataset as explained in [section 9](#9-dataset).
3. Then, open [src/config.py](src/config.py) and set `OUT` to a folder for the large files, such as the features, the trained models and the figures.
4. Finally, open the project folder in VS Code and run the notebooks in order. If you use another Jupyter client, add the project folder to `PYTHONPATH` first, so that `src` can be imported.

The trained models are not included, because they are stored outside the repository. They can be trained again with `03c_train_5seeds`, which took about 70 minutes on our GPU. However, a new training does not give exactly the same models. For this reason, `06_test` accepts only the original frozen models; moreover, it does not run again while `results/test/DONE.json` exists.

## 11. Use of generative AI

We used Claude (Anthropic) to correct grammatical errors, improve the organization and clarity of the paper, and refine the figure titles. In addition, we used Canva AI to edit the presentation. All experiments, and analysis were carried out by the authors.
