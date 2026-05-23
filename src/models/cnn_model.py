import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import (
    CNN_MODEL_PATH, CNN_FILTERS, CNN_KERNEL_SIZE,
    CNN_EPOCHS, CNN_BATCH_SIZE, TARGET_COLUMN, RANDOM_STATE
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_cnn_model(input_shape: tuple, filters: int = CNN_FILTERS, kernel_size: int = CNN_KERNEL_SIZE):
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Conv1D(filters, kernel_size, activation="relu", padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling1D(pool_size=2, padding="same"),
        keras.layers.Conv1D(filters // 2, kernel_size, activation="relu", padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    logger.info(f"Built CNN model: filters={filters}, kernel_size={kernel_size}")
    model.summary(print_fn=logger.info)
    return model


def train_cnn(df: pd.DataFrame) -> object:
    from tensorflow import keras
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number]).values
    y = df[TARGET_COLUMN].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Reshape for Conv1D: (samples, features, 1)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    model = build_cnn_model(input_shape=(X_train.shape[1], 1))
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(
        X_train, y_train,
        epochs=CNN_EPOCHS,
        batch_size=CNN_BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    logger.info(f"CNN Evaluation:\n{classification_report(y_test, y_pred)}")
    os.makedirs(os.path.dirname(CNN_MODEL_PATH), exist_ok=True)
    model.save(CNN_MODEL_PATH)
    logger.info(f"Model saved to {CNN_MODEL_PATH}")
    return model


def load_cnn_model():
    from tensorflow import keras
    if not os.path.exists(CNN_MODEL_PATH):
        raise FileNotFoundError(f"CNN model not found at {CNN_MODEL_PATH}")
    model = keras.models.load_model(CNN_MODEL_PATH)
    logger.info(f"Loaded CNN model from {CNN_MODEL_PATH}")
    return model


if __name__ == "__main__":
    from src.config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    train_cnn(df)
