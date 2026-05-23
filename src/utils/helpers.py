import pandas as pd
import numpy as np
import os
import sys
import time
import hashlib
from typing import Union

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def timer(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} completed in {elapsed:.3f}s")
        return result
    return wrapper


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def file_hash(filepath: str, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def split_features_labels(df: pd.DataFrame, target: str = "label") -> tuple:
    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target] if target in df.columns else None
    return X, y


def load_csv_safe(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {filepath}: {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def to_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def batch_generator(X: np.ndarray, batch_size: int = 256):
    for i in range(0, len(X), batch_size):
        yield X[i : i + batch_size]


def validate_dataframe(df: pd.DataFrame, required_columns: list) -> bool:
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return False
    return True
