import pandas as pd
import numpy as np
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import (
    AUTOENCODER_MODEL_PATH, AUTOENCODER_ENCODING_DIM,
    AUTOENCODER_EPOCHS, AUTOENCODER_BATCH_SIZE,
    AUTOENCODER_THRESHOLD, TARGET_COLUMN, RANDOM_STATE
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_autoencoder(input_dim: int, encoding_dim: int = AUTOENCODER_ENCODING_DIM):
    from tensorflow import keras
    inputs   = keras.layers.Input(shape=(input_dim,))
    encoded  = keras.layers.Dense(128, activation="relu")(inputs)
    encoded  = keras.layers.Dense(64, activation="relu")(encoded)
    bottleneck = keras.layers.Dense(encoding_dim, activation="relu")(encoded)
    decoded  = keras.layers.Dense(64, activation="relu")(bottleneck)
    decoded  = keras.layers.Dense(128, activation="relu")(decoded)
    outputs  = keras.layers.Dense(input_dim, activation="linear")(decoded)

    autoencoder = keras.Model(inputs, outputs, name="autoencoder")
    autoencoder.compile(optimizer="adam", loss="mse")
    logger.info(f"Built Autoencoder: input_dim={input_dim}, encoding_dim={encoding_dim}")
    autoencoder.summary(print_fn=logger.info)
    return autoencoder


def train_autoencoder(df: pd.DataFrame) -> tuple:
    from tensorflow import keras
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].select_dtypes(include=[np.number]).values

    # Train only on normal traffic
    if TARGET_COLUMN in df.columns:
        normal_mask = df[TARGET_COLUMN] == 0
        X_normal = df.loc[normal_mask, feature_cols].select_dtypes(include=[np.number]).values
    else:
        X_normal = X

    model = build_autoencoder(input_dim=X_normal.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(
        X_normal, X_normal,
        epochs=AUTOENCODER_EPOCHS,
        batch_size=AUTOENCODER_BATCH_SIZE,
        validation_split=0.1,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    reconstructions = model.predict(X)
    mse = np.mean(np.power(X - reconstructions, 2), axis=1)
    threshold = np.percentile(mse[df[TARGET_COLUMN] == 0], 95) if TARGET_COLUMN in df.columns else AUTOENCODER_THRESHOLD
    logger.info(f"Autoencoder reconstruction threshold (95th pct normal): {threshold:.6f}")

    os.makedirs(os.path.dirname(AUTOENCODER_MODEL_PATH), exist_ok=True)
    model.save(AUTOENCODER_MODEL_PATH)
    logger.info(f"Model saved to {AUTOENCODER_MODEL_PATH}")
    return model, threshold


def detect_anomalies(model, X: np.ndarray, threshold: float = AUTOENCODER_THRESHOLD) -> np.ndarray:
    reconstructions = model.predict(X)
    mse = np.mean(np.power(X - reconstructions, 2), axis=1)
    return (mse > threshold).astype(int)


def load_autoencoder():
    from tensorflow import keras
    if not os.path.exists(AUTOENCODER_MODEL_PATH):
        raise FileNotFoundError(f"Autoencoder model not found at {AUTOENCODER_MODEL_PATH}")
    if os.path.getsize(AUTOENCODER_MODEL_PATH) == 0:
        raise ValueError(f"Autoencoder model file is empty: {AUTOENCODER_MODEL_PATH}. Retrain it first.")
    model = keras.models.load_model(AUTOENCODER_MODEL_PATH, compile=False)
    logger.info(f"Loaded Autoencoder from {AUTOENCODER_MODEL_PATH}")
    return model


if __name__ == "__main__":
    from src.config import SAMPLE_TEST_PATH
    from preprocessing.clean_data import clean_pipeline
    from preprocessing.feature_engineering import engineer_features
    from preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(SAMPLE_TEST_PATH)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    train_autoencoder(df)
