import pandas as pd
import numpy as np
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import AUTOENCODER_THRESHOLD, TARGET_COLUMN
from src.utils.logger import get_logger

logger = get_logger(__name__)


def reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    reconstructions = model.predict(X, verbose=0)
    mse = np.mean(np.power(X - reconstructions, 2), axis=1)
    return mse


def detect_with_autoencoder(
    model,
    X: np.ndarray,
    threshold: float = AUTOENCODER_THRESHOLD
) -> dict:
    mse = reconstruction_error(model, X)
    predictions = (mse > threshold).astype(int)
    anomaly_indices = np.where(predictions == 1)[0].tolist()
    anomaly_count = int(predictions.sum())
    logger.info(
        f"Anomaly detection: {anomaly_count}/{len(X)} samples flagged "
        f"(threshold={threshold:.6f})"
    )
    return {
        "predictions":      predictions,
        "mse":              mse,
        "threshold":        threshold,
        "anomaly_count":    anomaly_count,
        "anomaly_ratio":    anomaly_count / max(len(X), 1),
        "anomaly_indices":  anomaly_indices,
    }


def adaptive_threshold(mse_scores: np.ndarray, sensitivity: float = 0.95) -> float:
    threshold = float(np.percentile(mse_scores, sensitivity * 100))
    logger.info(f"Adaptive threshold @ {sensitivity*100:.0f}th percentile: {threshold:.6f}")
    return threshold


def sliding_window_detection(
    model,
    X: np.ndarray,
    window_size: int = 50,
    threshold: float = AUTOENCODER_THRESHOLD
) -> pd.DataFrame:
    records = []
    for i in range(0, len(X) - window_size + 1, window_size // 2):
        window = X[i : i + window_size]
        mse = reconstruction_error(model, window)
        anomaly_rate = float((mse > threshold).mean())
        records.append({
            "window_start":  i,
            "window_end":    i + window_size,
            "mean_mse":      float(mse.mean()),
            "anomaly_rate":  anomaly_rate,
            "alert":         anomaly_rate > 0.1,
        })
    df = pd.DataFrame(records)
    alerts = df[df["alert"]].shape[0]
    logger.info(f"Sliding-window detection: {alerts} alert windows out of {len(df)}")
    return df


if __name__ == "__main__":
    from models.autoencoder import load_autoencoder, train_autoencoder
    from config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline

    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number]).values

    try:
        model = load_autoencoder()
    except FileNotFoundError:
        model, _ = train_autoencoder(df)

    result = detect_with_autoencoder(model, X)
    print(f"Anomalies detected: {result['anomaly_count']}")
    window_df = sliding_window_detection(model, X)
    print(window_df.head())
