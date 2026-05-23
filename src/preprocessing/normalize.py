import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import DATA_PROCESSED_DIR, TARGET_COLUMN
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCALER_PATH = os.path.join(DATA_PROCESSED_DIR, "scaler.pkl")


def get_feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COLUMN]


def fit_scaler(df: pd.DataFrame, method: str = "standard") -> tuple:
    feature_cols = get_feature_columns(df)
    if method == "minmax":
        scaler = MinMaxScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    logger.info(f"Fitted {method} scaler and saved to {SCALER_PATH}")
    return df, scaler


def apply_scaler(df: pd.DataFrame, scaler=None) -> pd.DataFrame:
    if scaler is None:
        if not os.path.exists(SCALER_PATH):
            return df  # no scaler yet — return unscaled (will be fit below)
        scaler = joblib.load(SCALER_PATH)
        logger.info(f"Loaded scaler from {SCALER_PATH}")
    feature_cols = get_feature_columns(df)
    known_cols = [c for c in feature_cols if hasattr(scaler, "feature_names_in_") and c in scaler.feature_names_in_]
    if not known_cols:
        logger.warning("Scaler feature mismatch — refitting scaler on current data.")
        df, _ = fit_scaler(df)
        return df
    df[known_cols] = scaler.transform(df[known_cols])
    return df


def normalize_pipeline(df: pd.DataFrame, method: str = "standard", fit: bool = True) -> pd.DataFrame:
    if fit or not os.path.exists(SCALER_PATH):
        if not fit:
            logger.warning("Scaler not found — fitting a new scaler on this data.")
        df, _ = fit_scaler(df, method=method)
    else:
        df = apply_scaler(df)
    return df


if __name__ == "__main__":
    from config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    print(df.describe())
