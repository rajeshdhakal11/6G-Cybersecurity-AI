import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import RF_MODEL_PATH, RF_N_ESTIMATORS, TARGET_COLUMN, RANDOM_STATE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_rf_model(n_estimators: int = RF_N_ESTIMATORS, random_state: int = RANDOM_STATE):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    logger.info(f"Built RandomForest with {n_estimators} estimators")
    return model


def train_rf(df: pd.DataFrame) -> RandomForestClassifier:
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model = build_rf_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    logger.info(f"Random Forest Evaluation:\n{classification_report(y_test, y_pred)}")
    os.makedirs(os.path.dirname(RF_MODEL_PATH), exist_ok=True)
    joblib.dump(model, RF_MODEL_PATH)
    logger.info(f"Model saved to {RF_MODEL_PATH}")
    return model


def load_rf_model() -> RandomForestClassifier:
    if not os.path.exists(RF_MODEL_PATH):
        raise FileNotFoundError(f"RF model not found at {RF_MODEL_PATH}")
    model = joblib.load(RF_MODEL_PATH)
    logger.info(f"Loaded RF model from {RF_MODEL_PATH}")
    return model


if __name__ == "__main__":
    from src.config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    train_rf(df)
