"""
preprocessing.py
------------------
Prepares NSL-KDD data for model training:
- Encodes categorical features (protocol_type, service, flag)
- Encodes the target label (threat_category)
- Scales numeric features
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
DROP_COLUMNS = ["label", "difficulty"]  # not used as model features
TARGET_COLUMN = "threat_category"


def encode_categorical_features(df: pd.DataFrame, encoders: dict = None):
    """
    Label-encodes categorical columns. If `encoders` is provided (dict of
    fitted LabelEncoders), reuse them for consistent encoding on new data
    (e.g. at prediction time). Otherwise, fit new encoders.
    """
    df = df.copy()
    fitted_encoders = encoders or {}

    for col in CATEGORICAL_COLUMNS:
        if col not in fitted_encoders:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            fitted_encoders[col] = le
        else:
            le = fitted_encoders[col]
            # Handle unseen categories gracefully by mapping to a known class
            df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])

    return df, fitted_encoders


def prepare_features_and_labels(df: pd.DataFrame, target_encoder: LabelEncoder = None):
    """Splits dataframe into X (features) and y (encoded target)."""
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    y_raw = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])

    if target_encoder is None:
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y_raw)
    else:
        y = target_encoder.transform(y_raw)

    return X, y, target_encoder


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame = None, scaler: StandardScaler = None):
    """Fits (or reuses) a StandardScaler on the feature set."""
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)

    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler

    return X_train_scaled, scaler
