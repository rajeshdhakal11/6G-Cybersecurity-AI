import pandas as pd
import numpy as np
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR, TARGET_COLUMN,
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, LABEL_NORMAL, LABEL_ATTACK
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

NSL_KDD_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
NSL_KDD_COLUMNS_WITH_DIFFICULTY = NSL_KDD_COLUMNS + ["difficulty"]


def load_raw_data(filepath: str) -> pd.DataFrame:
    logger.info(f"Loading raw data from {filepath}")
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(filepath)
        if TARGET_COLUMN not in df.columns:
            if len(df.columns) == len(NSL_KDD_COLUMNS):
                logger.info("CSV appears to be headerless NSL-KDD format — reloading with predefined column names")
                df = pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS)
            elif len(df.columns) == len(NSL_KDD_COLUMNS_WITH_DIFFICULTY):
                logger.info("CSV appears to be headerless NSL-KDD+difficulty format — reloading and dropping difficulty column")
                df = pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS_WITH_DIFFICULTY)
                df = df.drop(columns=["difficulty"])
    elif ext in (".txt", ".data"):
        df = pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"Dropped {before - len(df)} duplicate rows")
    return df


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [col for col in NUMERIC_FEATURES if col in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isnull().sum().sum()
    if missing > 0:
        logger.warning(f"Found {missing} missing values — filling with column median/mode")
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        logger.info("No missing values found")
    return df


def binarize_labels(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(
            lambda x: 0 if str(x).strip().lower() == LABEL_NORMAL else 1
        )
        logger.info(f"Label distribution:\n{df[TARGET_COLUMN].value_counts().to_dict()}")
    return df


def remove_outliers_iqr(df: pd.DataFrame, multiplier: float = 3.0) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET_COLUMN in numeric_cols:
        numeric_cols.remove(TARGET_COLUMN)
    before = len(df)
    for col in numeric_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    logger.info(f"Removed {before - len(df)} outlier rows")
    return df


def save_processed(df: pd.DataFrame, filename: str = "cleaned_data.csv") -> str:
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(DATA_PROCESSED_DIR, filename)
    df.to_csv(out_path, index=False)
    logger.info(f"Saved cleaned data to {out_path}")
    return out_path


def clean_pipeline(filepath: str, remove_outliers: bool = False) -> pd.DataFrame:
    df = load_raw_data(filepath)
    df = drop_duplicates(df)
    df = coerce_numeric_columns(df)
    df = handle_missing_values(df)
    df = binarize_labels(df)
    if remove_outliers:
        df = remove_outliers_iqr(df)
    save_processed(df)
    return df


if __name__ == "__main__":
    import glob
    raw_files = glob.glob(os.path.join(DATA_RAW_DIR, "*.csv"))
    if raw_files:
        clean_pipeline(raw_files[0])
    else:
        logger.warning("No raw CSV files found in data/raw/")
