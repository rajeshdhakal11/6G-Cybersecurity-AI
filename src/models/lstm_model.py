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
    LSTM_MODEL_PATH, LSTM_UNITS, LSTM_DROPOUT,
    LSTM_EPOCHS, LSTM_BATCH_SIZE, TARGET_COLUMN, RANDOM_STATE
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_lstm_model(input_shape: tuple, units: int = LSTM_UNITS, dropout: float = LSTM_DROPOUT):
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.LSTM(units, return_sequences=True, dropout=dropout),
        keras.layers.LSTM(units // 2, dropout=dropout),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    logger.info(f"Built LSTM model: units={units}, dropout={dropout}")
    model.summary(print_fn=logger.info)
    return model


def train_lstm(df: pd.DataFrame) -> object:
    from tensorflow import keras
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number]).values
    y = df[TARGET_COLUMN].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Reshape for LSTM: (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test  = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    model = build_lstm_model(input_shape=(1, X_train.shape[2]))
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(
        X_train, y_train,
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    logger.info(f"LSTM Evaluation:\n{classification_report(y_test, y_pred)}")
    os.makedirs(os.path.dirname(LSTM_MODEL_PATH), exist_ok=True)
    model.save(LSTM_MODEL_PATH)
    logger.info(f"Model saved to {LSTM_MODEL_PATH}")
    return model


def load_lstm_model():
    from tensorflow import keras
    if not os.path.exists(LSTM_MODEL_PATH):
        raise FileNotFoundError(f"LSTM model not found at {LSTM_MODEL_PATH}")
    if os.path.getsize(LSTM_MODEL_PATH) == 0:
        raise ValueError(f"LSTM model file is empty: {LSTM_MODEL_PATH}. Retrain it first.")
    model = keras.models.load_model(LSTM_MODEL_PATH, compile=False)
    logger.info(f"Loaded LSTM model from {LSTM_MODEL_PATH}")
    return model


if __name__ == "__main__":
    from src.config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    train_lstm(df)
