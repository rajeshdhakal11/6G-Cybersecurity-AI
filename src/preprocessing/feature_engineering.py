import pandas as pd
import numpy as np
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from src.utils.logger import get_logger

logger = get_logger(__name__)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    existing_cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if existing_cats:
        df = pd.get_dummies(df, columns=existing_cats, drop_first=False)
        logger.info(f"One-hot encoded columns: {existing_cats}")
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    if "src_bytes" in df.columns and "dst_bytes" in df.columns:
        df["bytes_ratio"] = df["src_bytes"] / (df["dst_bytes"] + 1)
    if "count" in df.columns and "srv_count" in df.columns:
        df["count_diff"] = df["count"] - df["srv_count"]
    if "serror_rate" in df.columns and "rerror_rate" in df.columns:
        df["total_error_rate"] = df["serror_rate"] + df["rerror_rate"]
    logger.info("Added interaction features: bytes_ratio, count_diff, total_error_rate")
    return df


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    if numeric_cols:
        df["row_mean"]   = df[numeric_cols].mean(axis=1)
        df["row_std"]    = df[numeric_cols].std(axis=1).fillna(0)
        df["row_max"]    = df[numeric_cols].max(axis=1)
        df["row_min"]    = df[numeric_cols].min(axis=1)
        logger.info("Added row-level statistical features")
    return df


def select_top_features(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    from sklearn.ensemble import RandomForestClassifier  # local import to keep optional
    if TARGET_COLUMN not in df.columns:
        logger.warning("Target column not found — skipping feature selection")
        return df
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[TARGET_COLUMN]
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    top_cols = importances.nlargest(top_n).index.tolist()
    logger.info(f"Top {top_n} features selected: {top_cols}")
    return df[top_cols + [TARGET_COLUMN]]


def engineer_features(df: pd.DataFrame, select_features: bool = False) -> pd.DataFrame:
    df = encode_categoricals(df)
    df = add_interaction_features(df)
    df = add_statistical_features(df)
    if select_features:
        df = select_top_features(df)
    return df


if __name__ == "__main__":
    from preprocessing.clean_data import clean_pipeline
    from config import SAMPLE_TEST_PATH
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    print(df.shape)
    print(df.head())
