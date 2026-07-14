# AI-Based Network Intrusion Detection System

An end-to-end machine learning system that classifies network traffic as
**Normal**, **Suspicious**, or **Malicious**, trained on the NSL-KDD dataset,
with a Flask-based SOC-inspired dashboard for real-time classification.

## Overview

- **Dataset:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (KDDTrain+ / KDDTest+) — 125,973 training records, 22,544 test records, 41 network traffic features.
- **Task:** 3-class classification — the 40+ raw NSL-KDD attack labels are grouped into `Normal`, `Suspicious` (probing/reconnaissance attacks), and `Malicious` (DoS, R2L, U2R attacks).
- **Models trained:** Logistic Regression, Decision Tree, Random Forest, SVM.
- **Best model:** Random Forest (selected based on weighted F1-score on the held-out test set).

## Project Structure

```
ai-based-network-ids/
├── data/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── models/                  # generated after training
│   ├── best_model.pkl
│   ├── encoders.pkl
│   ├── scaler.pkl
│   ├── target_encoder.pkl
│   └── feature_columns.pkl
├── templates/
│   └── index.html
├── data_loader.py
├── preprocessing.py
├── model_training.py
├── predict.py
├── app.py
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/Akshobhya118/ai-based-network-ids.git
cd ai-based-network-ids
pip install -r requirements.txt
```

Download the NSL-KDD dataset files (`KDDTrain+.txt`, `KDDTest+.txt`) into the
`data/` folder. Source: https://github.com/jmnwong/NSL-KDD-Dataset

## Usage

**1. Train the model:**

```bash
python model_training.py            # trains on the full dataset
python model_training.py 25000      # optional: train on a stratified sample for faster iteration
```

This benchmarks all four algorithms, prints a classification report, and
saves the best-performing model + preprocessing artifacts to `models/`.

**2. Run a single prediction from the command line:**

```bash
python predict.py
```

**3. Launch the web dashboard:**

```bash
python app.py
```

Then open `http://localhost:5000` in your browser. Enter network traffic
parameters manually and get a real-time threat classification.

## Model Performance

On the full NSL-KDD test set (22,544 records):

| Model               | Accuracy | F1 (weighted) |
|---------------------|----------|----------------|
| Logistic Regression | ~0.74    | ~0.74          |
| Decision Tree       | ~0.76    | ~0.75          |
| **Random Forest**   | **~0.76**| **~0.75**      |
| SVM                 | ~0.75    | ~0.74          |

*(Exact numbers vary slightly by random seed / environment — re-run `model_training.py` to reproduce.)*

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression, Decision Tree, Random Forest, SVM)
- Flask, HTML/CSS (SOC-inspired dark UI)
- Pickle for model serialization

## Notes

- The NSL-KDD dataset's original labels represent 40+ specific attack types
  (e.g. `neptune`, `smurf`, `satan`); this project groups them into 3
  higher-level threat categories for a clearer, more actionable classification.
- Feature scaling and categorical encoding are fit on the training set only
  and reused consistently at prediction time to avoid data leakage.
