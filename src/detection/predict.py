import pandas as pd
import numpy as np
import joblib
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import (
    RF_MODEL_PATH, SVM_MODEL_PATH, LSTM_MODEL_PATH,
    CNN_MODEL_PATH, TARGET_COLUMN
)
from src.preprocessing.clean_data import clean_pipeline
from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.normalize import normalize_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_model(model_type: str):
    if model_type == "rf":
        return joblib.load(RF_MODEL_PATH)
    elif model_type == "svm":
        return joblib.load(SVM_MODEL_PATH)
    elif model_type in ("lstm", "cnn", "autoencoder"):
        from tensorflow import keras
        paths = {"lstm": LSTM_MODEL_PATH, "cnn": CNN_MODEL_PATH}
        from src.config import AUTOENCODER_MODEL_PATH
        paths["autoencoder"] = AUTOENCODER_MODEL_PATH
        model_path = paths[model_type]
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}. Train it first.")
        if os.path.getsize(model_path) == 0:
            raise ValueError(f"Model file is empty: {model_path}. Retrain the {model_type} model.")
        return keras.models.load_model(model_path, compile=False)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def predict(df: pd.DataFrame, model_type: str = "rf") -> pd.DataFrame:
    model = load_model(model_type)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number]).values

    if model_type == "lstm":
        X = X.reshape((X.shape[0], 1, X.shape[1]))
        probs = model.predict(X).flatten()
        preds = (probs > 0.5).astype(int)
    elif model_type == "cnn":
        X = X.reshape((X.shape[0], X.shape[1], 1))
        probs = model.predict(X).flatten()
        preds = (probs > 0.5).astype(int)
    elif model_type == "autoencoder":
        from config import AUTOENCODER_THRESHOLD
        reconstructions = model.predict(X)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        preds = (mse > AUTOENCODER_THRESHOLD).astype(int)
        probs = mse
    else:
        if hasattr(model, "feature_names_in_"):
            # align columns to what the model was trained on
            X_input = df[feature_cols].select_dtypes(include=[np.number])
            train_cols = list(model.feature_names_in_)
            for c in train_cols:
                if c not in X_input.columns:
                    X_input[c] = 0
            X_input = X_input[train_cols]
        else:
            X_input = X
        preds = model.predict(X_input)
        probs = model.predict_proba(X_input)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)

    result = df.copy()
    result["prediction"] = preds
    result["confidence"] = probs
    result["label"] = result["prediction"].map({0: "normal", 1: "attack"})
    logger.info(f"Predictions: {np.bincount(preds.astype(int)).tolist()} [normal, attack]")
    return result


def predict_from_file(filepath: str, model_type: str = "rf") -> pd.DataFrame:
    df = clean_pipeline(filepath)
    df = engineer_features(df)
    df = normalize_pipeline(df, fit=False)
    return predict(df, model_type=model_type)


if __name__ == "__main__":
    from config import SAMPLE_TEST_PATH
    results = predict_from_file(SAMPLE_TEST_PATH, model_type="rf")
    print(results[["prediction", "confidence", "label"]].head(10))
