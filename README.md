[README.md](https://github.com/user-attachments/files/36578096/README.md)
# SpamLens - Detecting Spam Messages Using Bayesian Classification

CSCI 4511W · Sarrah Abdullahi · December 2026

A from-scratch sparse Multinomial Naive Bayes spam classifier, validated against scikit-learn, evaluated on the UCI SMS Spam Collection with cost-sensitive threshold selection and a spelling-perturbation stress test.

**Headline result:** TF-IDF word features with Multinomial Naive Bayes (alpha = 0.1) reach **F1 = 0.980** on spam in a held-out set of 1,032 messages, and the custom implementation matches scikit-learn's predictions on every held-out message.

## Contents

- [Results](#results)
- [Project structure](#project-structure)
- [Running the project](#running-the-project)
- [Method](#method)
- [Dataset attribution](#dataset-attribution)

## Results

Holdout set (1,032 messages), selected configuration: normalized word-level TF-IDF, MultinomialNB, alpha = 0.1. In this README, "ham" means a legitimate (non-spam) message.

TF-IDF weights each word by how often it appears in a message compared with how common it is across all messages, so distinctive words count more than everyday ones.

| Metric | Value |
|---|---|
| Accuracy | 0.9952 |
| Precision (spam) | 0.9843 |
| Recall (spam) | 0.9766 |
| F1 (spam) | 0.9804 |
| Stress-test F1 (synthetic spelling noise) | 0.8905 |

Confusion matrix:

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 902 | 2 |
| **Actual spam** | 3 | 125 |

Notes:

- The custom implementation matches library count-based predictions on all 1,032 held-out messages and passes the unit tests.
- The stress test is synthetic and does not prove real-world robustness.
- Scores are not calibrated probabilities.

## Project structure

```text
.
├── experiment.py         # full pipeline: cleaning, model, search, evaluation, plots
├── test_experiment.py    # unit tests
├── predict.py            # command-line demo of the selected model
├── requirements.txt
├── SMS_Classification.ipynb #Colab folder to recreate, currently in progress
├── data/                 # unchanged UCI dataset + original readme
└── results/              # CSV, JSON, and PDF outputs
```

- **experiment.py** covers data cleaning, the custom sparse Multinomial Naive Bayes (written from scratch, without scikit-learn), scikit-learn comparisons, cross-validated hyperparameter search, held-out evaluation, cost-sensitive threshold selection, the spelling stress test, the learning curve, and export of metrics and plots.
- **test_experiment.py** checks a hand-calculated probability, parity with scikit-learn on fractional features, normalization, and a duplicate-free split.
- **results/** holds the actual experiment outputs. Split files list which rows of the original dataset went into each split (counting from 1). Error files list misclassified rows by ID, score, and length, without including message text.

## Running the project

### Locally (macOS/Linux)

Requires Python 3.12 (tested with 3.12.16). From the folder containing `experiment.py`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_experiment.py
python experiment.py
```

Try the demo classifier:

```bash
python predict.py "Are we still meeting for lunch tomorrow?"
python predict.py "Congratulations! Claim your free prize today" --threshold 0.65
```

- The full experiment takes about a minute on the development machine (CPU-dependent).
- No API key, GPU, or internet is needed after installing dependencies.
- Outputs go to `results/`; use `--out` to choose another directory.
- Everything runs locally, and predictions use message text only.

## Method

1. **Cleaning:** the official file has 5,574 messages. Removing exact duplicates (after normalizing case and whitespace) leaves 5,159.
2. **Split:** stratified 80/20 split with random seed 4511, giving 4,127 development and 1,032 holdout messages.
3. **Features:** vocabulary and IDF weights are fitted only on training subsets, so no information from the validation or holdout data influences training.
4. **Model selection:** mean cross-validated spam F1 selects the smoothing parameter and Bayesian configuration.
5. **Evaluation:** the holdout set is used only for the reported metrics.
6. **Threshold tuning:** uses out-of-fold scores from the development set.

## Dataset attribution

Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

- Official source: https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The included raw file is unchanged (SHA-256: `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`). Duplicate filtering happens only in memory during the experiment, and the original readme is retained.
- Public messages may contain personal or contact information, so avoid redistributing individual message examples in the report.
