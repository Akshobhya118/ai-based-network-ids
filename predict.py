"""
predict.py
-----------
Loads the trained model + preprocessing artifacts and predicts the
threat category (Normal / Suspicious / Malicious) for a single new
network traffic record.
"""

import pickle
import pandas as pd

from preprocessing import encode_categorical_features

MODELS_DIR = "models"


def load_artifacts():
    with open(f"{MODELS_DIR}/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{MODELS_DIR}/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open(f"{MODELS_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODELS_DIR}/target_encoder.pkl", "rb") as f:
        target_encoder = pickle.load(f)
    with open(f"{MODELS_DIR}/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open(f"{MODELS_DIR}/model_name.txt", "r") as f:
        model_name = f.read().strip()

    return model, encoders, scaler, target_encoder, feature_columns, model_name


def predict_single(record: dict) -> dict:
    """
    record: dict of raw feature values (must include all NSL-KDD features
    except 'label' and 'difficulty', e.g. protocol_type, service, flag,
    src_bytes, dst_bytes, etc.)
    """
    model, encoders, scaler, target_encoder, feature_columns, model_name = load_artifacts()

    df = pd.DataFrame([record])
    df, _ = encode_categorical_features(df, encoders=encoders)
    df = df[feature_columns]  # ensure correct column order

    X_scaled = scaler.transform(df)
    pred_idx = model.predict(X_scaled)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]

    # Confidence score, if the model supports predict_proba
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        confidence = round(float(max(proba)) * 100, 2)

    return {
        "prediction": pred_label,
        "confidence": confidence,
        "model_used": model_name,
    }


if __name__ == "__main__":
    # Example record: a normal-looking connection
    sample_record = {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 232, "dst_bytes": 8153, "land": 0, "wrong_fragment": 0,
        "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 1, "srv_count": 1, "serror_rate": 0.0, "srv_serror_rate": 0.0,
        "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 255,
        "dst_host_srv_count": 255, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    }

    result = predict_single(sample_record)
    print(result)
