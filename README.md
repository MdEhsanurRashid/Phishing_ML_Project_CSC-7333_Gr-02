# Phishing URL Detection: An Empirical Evaluation of Classical Machine Learning and Neural Network Models

**CSC 7333 Machine Learning, Group 2, Louisiana State University**

## Table of Contents

1. [Overview](#overview)
2. [Key Findings](#key-findings)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Results](#results)
6. [Explainability with SHAP](#explainability-with-shap)
7. [Repository Structure](#repository-structure)
8. [Getting Started](#getting-started)
9. [Limitations](#limitations)
10. [Report](#report)
11. [Team](#team)

## Overview

This project asks a simple question: how well do ordinary machine learning models detect phishing web pages, and is a neural network worth the extra effort? To find out, we trained eight classifiers on the same data, scored them in the same way, and then used SHAP to look inside each model and see which features it relies on.

| Family | Models |
|---|---|
| Tree-based | Decision Tree, Random Forest, XGBoost |
| Linear | Logistic Regression, Linear SVM |
| Instance-based | K-Nearest Neighbors |
| Probabilistic | Gaussian Naive Bayes |
| Neural network | MLP (PyTorch) |

## Key Findings

- **A leaking feature had to be removed.** Our first decision tree reached 100% accuracy, which was too good to be true. The cause was `URLSimilarityIndex`, a feature that almost gives away the label. We dropped it and retrained everything.
- **Most models perform very well.** Seven of the eight models score above 99.7% accuracy. XGBoost is the best at 99.998%. Naive Bayes is the only weak one at 93.7%.
- **The neural network is not better than the trees.** It scores 99.972%, but it takes the longest to train (79 seconds, against 5 seconds for Random Forest).
- **The models agree on what matters.** `IsHTTPS`, `HasSocialNet`, `NoOfSelfRef`, `NoOfExternalRef` and `LineOfCode` have the highest average SHAP rank across all eight models.

## Dataset

We used the [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) from the UCI Machine Learning Repository. It contains 235,795 web pages with 54 ready-made features each, plus a label.

### Class distribution

| Class | Label | Pages | Share |
|---|---|---|---|
| Phishing | 0 | 100,945 | 42.8% |
| Legitimate | 1 | 134,850 | 57.2% |

The classes are reasonably balanced, so we did not resample.

### Features

The features describe two things: the URL itself (length, number of digits and special characters, number of subdomains, whether it uses HTTPS) and the page behind it (lines of code, number of images, scripts and CSS files, whether it has a title, favicon, social network link or copyright text, and the number of links to the same site versus other sites).

### The leakage problem

A very shallow decision tree reached 100% test accuracy, so we fit a tree of depth 3 and checked which features it used. Only three appeared: `URLSimilarityIndex`, `LineOfCode` and `IsHTTPS`. `URLSimilarityIndex` measures how similar a page is to known legitimate sites. In this dataset nearly every legitimate page sits at 100, while about 98% of phishing pages score below 90, so the score separates the classes almost by itself. We removed it from every model. The reasoning is also written as a comment at the top of `src/common.py`.

## Methodology

### Preprocessing

All preprocessing lives in `src/common.py`, so every model sees exactly the same data.

1. Load the CSV and drop `URL`, `Domain`, `Title` and `URLSimilarityIndex`.
2. Convert the `TLD` column into integer category codes.
3. Split the data 80% / 20% into training (188,636 pages) and test (47,159 pages) sets. The split keeps the same class ratio in both parts and uses a fixed random seed of 42.
4. Standardize the features (mean 0, variance 1) for every model except the tree-based ones. The scaler is fitted on the training data only, so no test information leaks in.

### Models and settings

| Model | Family | Main settings |
|---|---|---|
| Decision Tree | Tree | `max_depth=15` |
| Random Forest | Tree | 300 trees, grown until leaves are pure |
| XGBoost | Tree | 400 rounds, `max_depth=6`, learning rate 0.1, 90% row and column sampling |
| Logistic Regression | Linear | up to 1,000 iterations |
| Linear SVM | Linear | `LinearSVC` (up to 5,000 iterations) with 3-fold probability calibration |
| K-Nearest Neighbors | Instance-based | 7 neighbors |
| Gaussian Naive Bayes | Probabilistic | default settings |
| Neural Network (MLP) | Neural network | see below |

We used the linear SVM because a kernel SVM is far too slow on almost 190,000 training rows. We wrapped it in a calibrator so that it can output probabilities, which are needed for ROC-AUC and SHAP.

### Neural network

The MLP has two hidden layers (128 and 64 units). Each layer is followed by ReLU, batch normalization and 20% dropout, and a single output unit gives the score. It is trained with binary cross-entropy and the Adam optimizer (learning rate 0.001) for 30 epochs with a batch size of 512. A page is predicted legitimate when the output probability is 0.5 or higher. Training uses a GPU if one is available and the CPU otherwise.

## Results

### Test-set scores

These are the scores on the held-out test set of 47,159 pages, sorted by F1. Precision, recall and F1 are measured for the legitimate class (label 1). The full numbers are in `reports/summary.csv`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training time |
|---|---|---|---|---|---|---|
| XGBoost | 99.998% | 99.996% | 100.000% | 99.998% | 1.0000 | 41.1 s |
| Random Forest | 99.989% | 99.985% | 99.996% | 99.991% | 1.0000 | 4.9 s |
| Linear SVM | 99.981% | 99.974% | 99.993% | 99.983% | 1.0000 | 5.0 s |
| Neural Network (MLP) | 99.972% | 99.985% | 99.967% | 99.976% | 1.0000 | 79.4 s |
| Logistic Regression | 99.919% | 99.911% | 99.948% | 99.930% | 1.0000 | 1.1 s |
| Decision Tree | 99.888% | 99.922% | 99.881% | 99.902% | 0.9985 | 2.5 s |
| K-Nearest Neighbors | 99.788% | 99.730% | 99.900% | 99.815% | 0.9994 | 0.6 s |
| Naive Bayes | 93.670% | 90.086% | 99.930% | 94.753% | 0.9605 | 0.7 s |

The neural network was trained on an NVIDIA Tesla V100 GPU. Times on your machine will differ.

### Errors by model

The test set has 20,189 phishing pages and 26,970 legitimate ones. For a phishing detector, a missed phishing page is the more dangerous mistake.

| Model | Phishing pages missed | Legitimate pages wrongly flagged |
|---|---|---|
| XGBoost | 1 | 0 |
| Random Forest | 4 | 1 |
| Linear SVM | 7 | 2 |
| Neural Network (MLP) | 4 | 9 |
| Logistic Regression | 24 | 14 |
| Decision Tree | 21 | 32 |
| K-Nearest Neighbors | 73 | 27 |
| Naive Bayes | 2,966 | 19 |

Naive Bayes almost never flags a legitimate page by mistake, but it lets through about 15% of the phishing pages. That fits how it works: it assumes the features are independent of each other, and many features here clearly are not (for example, the letter, digit and special-character counts of a URL move together).

## Explainability with SHAP

### Method

`src/shap_analysis.py` explains all eight models:

- **Tree models** (Decision Tree, Random Forest, XGBoost) use SHAP's exact `TreeExplainer` on a sample of 2,000 test pages.
- **The other five models** use SHAP's model-agnostic explainer with 50 background rows and 150 explained test pages. It is much slower, so the sample is kept small.

To compare the models on one scale, we ranked each model's features by importance and averaged the ranks.

### Findings

`IsHTTPS`, `HasSocialNet`, `NoOfSelfRef`, `NoOfExternalRef` and `LineOfCode` rank highest on average. The models do not agree on the exact order. The tree models lean on `LineOfCode` and the link counts, while the linear models and the neural network put more weight on `IsHTTPS` and the letter and special-character makeup of the URL. Still, the same group of features keeps appearing, which suggests the high scores come from real differences between phishing and legitimate pages and not from a single hidden shortcut.

### Output files

| Location | Contents |
|---|---|
| `reports/figures/<model>_bar.png` | Average feature importance for each model |
| `reports/figures/<model>_beeswarm.png` | How high and low feature values push each model's predictions |
| `reports/figures/shap_beeswarm.png` and `shap_importance_bar.png` | Overview SHAP plots |
| `reports/figures/shap_waterfall_phishing_example.png` | Step-by-step explanation of one phishing URL |
| `reports/figures/shap_waterfall_legit_example.png` | Step-by-step explanation of one legitimate URL |
| `reports/tables/combined_feature_importance.csv` | Importance of every feature for all eight models, plus the average rank |
| `reports/tables/shap_feature_importance.csv` | Additional feature-importance table |

## Repository Structure

```
phishing-ml-project/
├── src/
│   ├── common.py             # data loading, cleaning, splitting, scoring, saving results
│   ├── train.py              # Decision Tree, Random Forest, XGBoost
│   ├── train_classical.py    # Logistic Regression, KNN, Naive Bayes, Linear SVM
│   ├── train_nn.py           # PyTorch MLP
│   └── shap_analysis.py      # SHAP for all 8 models
├── dataset/
│   └── phiusiil_phishing.zip # the dataset (the CSV is inside)
├── models/                   # trained models (.joblib; .pt plus a scaler for the MLP)
├── reports/
│   ├── figures/              # SHAP plots
│   ├── tables/               # SHAP importance tables (CSV)
│   ├── final_report/         # project report (PDF) and its LaTeX source
│   ├── metrics.json          # full metrics for every model
│   └── summary.csv           # one-row-per-model score table
├── requirements.txt
└── README.md
```

## Getting Started

### Requirements

Python 3.11 or newer (we used 3.13). The packages are listed in `requirements.txt`.

### Installation

Windows (Command Prompt):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Prepare the dataset

The scripts read `dataset/phiusiil_phishing.csv`, but the repository only keeps the zipped copy. Unzip `dataset/phiusiil_phishing.zip` so that the CSV sits directly inside the `dataset` folder. You can also download the file again from the UCI page linked above and save it under that name.

### Run the code

Run the scripts from inside the `src` folder:

```
cd src
python train.py
python train_classical.py
python train_nn.py
python shap_analysis.py
```

Each training script adds its scores to `reports/metrics.json` and `reports/summary.csv` and saves its model in `models/`. The trained models are already included, so you can run `shap_analysis.py` on its own if you only want the SHAP outputs.

### Troubleshooting

If something fails, the usual causes are a missing CSV (see "Prepare the dataset"), running the scripts from the project root instead of `src`, or a Python version older than 3.11.

## Limitations

- **The scores apply to this dataset.** A model that scores 99.99% on a held-out slice of PhiUSIIL has learned that dataset very well. We did not test on phishing pages from other sources or other time periods, and real phishing keeps changing, so we would not expect the same accuracy in practice.
- **Other leaks may exist.** We removed the leak we found, but the remaining features come from the same collection process. Our report also notes a small domain overlap between the training and test data that we did not correct.
- **SHAP explains the model, not the world.** It shows what a model uses, not why phishing pages look the way they do. A feature like `IsHTTPS` is common on phishing sites today, so a model that relies on it could age badly.
- **The SHAP results for the five non-tree models use small samples.** 150 pages is enough to see the overall pattern, but individual values are noisier than for the tree models.

## Report

The full write-up, with the dataset analysis, the leakage investigation, the methodology and the SHAP discussion, is in `reports/final_report/`:

- `CSC_7333_Report.pdf` is the finished report.
- `main.tex` is the LaTeX source. It compiles with pdfLaTeX (for example in Overleaf), and all figures are embedded in the file, so no extra image folder is needed.

## Team

Md Ehsanur Rashid, Raihan Ul Haque, Mehedi Mohammad Polash, Mizbah Sresto, Iftekhar Alam and Syed Mostofa Asif.
