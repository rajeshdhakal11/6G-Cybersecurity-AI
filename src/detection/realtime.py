"""Real-time network intrusion detection.

Reads a CSV file row-by-row (simulating a live packet stream) and classifies
each sample with the chosen model.  Supports:
  - CLI live terminal feed  (used by `run.py stream`)
  - Generator mode          (used by the Flask /api/stream SSE endpoint)
"""

import os
import sys
import time
import datetime
import pandas as pd
import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.config import TARGET_COLUMN
from src.preprocessing.clean_data import clean_pipeline
from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.normalize import normalize_pipeline
from src.detection.predict import load_model
from src.utils.logger import get_logger

logger = get_logger(__name__)

_ALERT = "[ATTACK]"
_OK    = "[NORMAL]"


def _preprocess_row(row_df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering + normalization to a single-row DataFrame."""
    df = engineer_features(row_df)
    df = normalize_pipeline(df, fit=False)
    return df


def _classify_row(model, row_df: pd.DataFrame) -> dict:
    """Return a dict with prediction, confidence, label for one row."""
    feature_cols = [c for c in row_df.columns if c != TARGET_COLUMN]
    X = row_df[feature_cols].select_dtypes(include=[np.number])

    if hasattr(model, "feature_names_in_"):
        train_cols = list(model.feature_names_in_)
        for c in train_cols:
            if c not in X.columns:
                X[c] = 0
        X = X[train_cols]

    pred = int(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        conf = float(model.predict_proba(X)[0][1])
    else:
        conf = float(pred)

    return {
        "prediction": pred,
        "confidence": round(conf, 4),
        "label":      "attack" if pred == 1 else "normal",
        "timestamp":  datetime.datetime.now().isoformat(timespec="milliseconds"),
    }


def stream_from_file(
    filepath: str,
    model_type: str = "rf",
    interval: float = 0.5,
    max_rows: int = 0,
) -> None:
    """Print live predictions to the terminal row by row.

    Args:
        filepath:   Path to a CSV dataset (NSL-KDD format).
        model_type: Model key — rf, svm, lstm, cnn.
        interval:   Seconds to wait between rows (simulates packet rate).
        max_rows:   Stop after this many rows (0 = unlimited).
    """
    model = load_model(model_type)

    # Load + clean the whole file once so categorical encoding is consistent
    full_df = clean_pipeline(filepath)
    full_df = engineer_features(full_df)
    full_df = normalize_pipeline(full_df, fit=False)

    feature_cols = [c for c in full_df.columns if c != TARGET_COLUMN]
    total = len(full_df)
    attacks = 0

    sep = "-" * 60
    print(f"\n{sep}")
    print(f"  6G Cybersecurity AI - Real-Time Detection")
    print(f"  Model: {model_type.upper()}  |  Source: {os.path.basename(filepath)}")
    print(f"  Rows: {total}  |  Interval: {interval}s")
    print(sep)
    print(f"  {'#':<5} {'Time':<15} {'Label':<10} {'Confidence':<12} {'Status'}")
    print(sep)

    for idx, row in full_df.iterrows():
        if max_rows and idx >= max_rows:
            break

        row_df = pd.DataFrame([row])
        X = row_df[feature_cols].select_dtypes(include=[np.number])

        if hasattr(model, "feature_names_in_"):
            train_cols = list(model.feature_names_in_)
            for c in train_cols:
                if c not in X.columns:
                    X[c] = 0
            X = X[train_cols]

        X = X.astype(np.float64)
        pred = int(model.predict(X)[0])
        conf = float(model.predict_proba(X)[0][1]) if hasattr(model, "predict_proba") else float(pred)
        label = "attack" if pred == 1 else "normal"
        status = _ALERT if pred == 1 else _OK
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:12]

        if pred == 1:
            attacks += 1

        print(f"  {idx+1:<5} {ts:<15} {label:<10} {conf:<12.4f} {status}")
        time.sleep(interval)

    sep = "-" * 60
    print(sep)
    print(f"  Done - {total} samples processed, {attacks} attacks detected ({attacks/max(total,1)*100:.1f}%)")
    print(f"{sep}\n")


def stream_generator(
    filepath: str,
    model_type: str = "rf",
    interval: float = 0.2,
    max_rows: int = 200,
):
    """Yield SSE-formatted strings for Flask streaming endpoint.

    Each yielded value is a Server-Sent Events 'data: ...' line.
    """
    import json

    model = load_model(model_type)
    full_df = clean_pipeline(filepath)
    full_df = engineer_features(full_df)
    full_df = normalize_pipeline(full_df, fit=False)

    feature_cols = [c for c in full_df.columns if c != TARGET_COLUMN]
    total = min(len(full_df), max_rows) if max_rows else len(full_df)

    for idx, row in full_df.head(total).iterrows():
        row_df = pd.DataFrame([row])
        X = row_df[feature_cols].select_dtypes(include=[np.number])

        if hasattr(model, "feature_names_in_"):
            train_cols = list(model.feature_names_in_)
            for c in train_cols:
                if c not in X.columns:
                    X[c] = 0
            X = X[train_cols]

        X = X.astype(np.float64)
        pred = int(model.predict(X)[0])
        conf = float(model.predict_proba(X)[0][1]) if hasattr(model, "predict_proba") else float(pred)

        event = {
            "index":      int(idx),
            "prediction": pred,
            "confidence": round(conf, 4),
            "label":      "attack" if pred == 1 else "normal",
            "timestamp":  datetime.datetime.now().isoformat(timespec="milliseconds"),
        }
        yield f"data: {json.dumps(event)}\n\n"
        time.sleep(interval)

    yield 'data: {"status": "done"}\n\n'
