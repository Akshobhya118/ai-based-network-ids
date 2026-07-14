"""
model_training.py
-------------------
Trains and benchmarks four classification algorithms on the NSL-KDD
dataset (Logistic Regression, Decision Tree, Random Forest, SVM),
evaluates them, and serializes the best-performing model + preprocessing
artifacts (encoders, scaler) to disk using Pickle.
"""

import pickle
import time

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from data_loader import load_dataset, add_threat_category
from preprocessing import encode_categorical_features, prepare_features_and_labels, scale_features

MODELS_DIR = "models"


def get_candidate_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=20,
                                                  random_state=42, n_jobs=-1),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }


def train_and_evaluate(X_train, y_train, X_test, y_test, target_encoder, svm_sample_size=None):
    """
    svm_sample_size: SVM training time grows quickly with dataset size, so
    optionally train SVM on a smaller stratified sample of X_train/y_train
    while the other 3 models train on the full X_train/y_train passed in.
    """
    results = {}
    trained_models = {}

    for name, model in get_candidate_models().items():
        print(f"\nTraining: {name} ...")
        start = time.time()

        if name == "SVM" and svm_sample_size and svm_sample_size < len(X_train):
            import numpy as np
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X_train), size=svm_sample_size, replace=False)
            model.fit(X_train[idx], y_train[idx])
        else:
            model.fit(X_train, y_train)

        elapsed = time.time() - start

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print(f"  Accuracy: {acc:.4f} | F1 (weighted): {f1:.4f} | Train time: {elapsed:.1f}s")

        results[name] = {"accuracy": acc, "f1": f1, "train_time": elapsed}
        trained_models[name] = model

    return results, trained_models


def select_best_model(results: dict, trained_models: dict):
    best_name = max(results, key=lambda name: results[name]["f1"])
    print(f"\nBest performing model: {best_name} (F1={results[best_name]['f1']:.4f})")
    return best_name, trained_models[best_name]


def save_artifacts(model, encoders, scaler, target_encoder, feature_columns, model_name):
    import os
    os.makedirs(MODELS_DIR, exist_ok=True)

    with open(f"{MODELS_DIR}/best_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(f"{MODELS_DIR}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    with open(f"{MODELS_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{MODELS_DIR}/target_encoder.pkl", "wb") as f:
        pickle.dump(target_encoder, f)
    with open(f"{MODELS_DIR}/feature_columns.pkl", "wb") as f:
        pickle.dump(feature_columns, f)
    with open(f"{MODELS_DIR}/model_name.txt", "w") as f:
        f.write(model_name)

    print(f"\nSaved model + preprocessing artifacts to '{MODELS_DIR}/'")


def main(sample_size: int = None):
    """
    sample_size: if set, trains on a stratified random sample of this many
    rows instead of the full ~126K training set. Useful for fast local
    iteration, since SVM training time grows quickly with dataset size.
    Set to None to train on the full dataset (recommended for the final
    model you actually ship/report).
    """
    print("Loading NSL-KDD dataset ...")
    train_df = add_threat_category(load_dataset("data/KDDTrain+.txt"))
    test_df = add_threat_category(load_dataset("data/KDDTest+.txt"))

    if sample_size and sample_size < len(train_df):
        frac = sample_size / len(train_df)
        parts = [
            group.sample(frac=frac, random_state=42)
            for _, group in train_df.groupby("threat_category")
        ]
        train_df = pd.concat(parts).reset_index(drop=True)
        print(f"Using stratified sample of {len(train_df)} rows for faster training.")

    print("Encoding categorical features ...")
    train_df, encoders = encode_categorical_features(train_df)
    test_df, _ = encode_categorical_features(test_df, encoders=encoders)

    X_train, y_train, target_encoder = prepare_features_and_labels(train_df)
    X_test, y_test, _ = prepare_features_and_labels(test_df, target_encoder=target_encoder)

    feature_columns = list(X_train.columns)

    print("Scaling features ...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    results, trained_models = train_and_evaluate(
        X_train_scaled, y_train, X_test_scaled, y_test, target_encoder,
        svm_sample_size=15000,
    )

    best_name, best_model = select_best_model(results, trained_models)

    y_pred = best_model.predict(X_test_scaled)
    print("\nClassification Report (best model):")
    print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

    save_artifacts(best_model, encoders, scaler, target_encoder, feature_columns, best_name)


if __name__ == "__main__":
    import sys
    # Usage: python model_training.py [sample_size]
    # e.g. `python model_training.py 15000` for a fast run on 15K rows,
    # or `python model_training.py` with no argument for the full dataset.
    size = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_size=size)
