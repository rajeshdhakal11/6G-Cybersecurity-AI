import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import SVM_MODEL_PATH, SVM_KERNEL, SVM_C, TARGET_COLUMN, RANDOM_STATE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_svm_model(kernel: str = SVM_KERNEL, C: float = SVM_C):
    model = SVC(
        kernel=kernel,
        C=C,
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_STATE,
    )
    logger.info(f"Built SVM with kernel={kernel}, C={C}")
    return model


def train_svm(df: pd.DataFrame) -> SVC:
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model = build_svm_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    logger.info(f"SVM Evaluation:\n{classification_report(y_test, y_pred)}")
    os.makedirs(os.path.dirname(SVM_MODEL_PATH), exist_ok=True)
    joblib.dump(model, SVM_MODEL_PATH)
    logger.info(f"Model saved to {SVM_MODEL_PATH}")
    return model


def load_svm_model() -> SVC:
    if not os.path.exists(SVM_MODEL_PATH):
        raise FileNotFoundError(f"SVM model not found at {SVM_MODEL_PATH}")
    model = joblib.load(SVM_MODEL_PATH)
    logger.info(f"Loaded SVM model from {SVM_MODEL_PATH}")
    return model


if __name__ == "__main__":
    from src.config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    train_svm(df)
