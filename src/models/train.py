import argparse
import os
import sys

# Support running both directly (python src/models/train.py) and via run.py from root
_src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_root_dir = os.path.dirname(_src_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from src.config import SAMPLE_TEST_PATH
from src.preprocessing.clean_data import clean_pipeline
from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.normalize import normalize_pipeline
from src.models.random_forest import train_rf
from src.models.svm_model import train_svm
from src.models.lstm_model import train_lstm
from src.models.cnn_model import train_cnn
from src.models.autoencoder import train_autoencoder
from src.utils.logger import get_logger

logger = get_logger(__name__)

AVAILABLE_MODELS = {
    "rf":          train_rf,
    "svm":         train_svm,
    "lstm":        train_lstm,
    "cnn":         train_cnn,
    "autoencoder": train_autoencoder,
}


def prepare_data(filepath: str):
    logger.info("Starting data preparation pipeline")
    df = clean_pipeline(filepath)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    logger.info(f"Data prepared — shape: {df.shape}")
    return df


def train_model(model_name: str, df):
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(AVAILABLE_MODELS)}")
    logger.info(f"Training model: {model_name}")
    result = AVAILABLE_MODELS[model_name](df)
    logger.info(f"Training complete for: {model_name}")
    return result


def train_all(df):
    results = {}
    for name in AVAILABLE_MODELS:
        try:
            results[name] = train_model(name, df)
        except Exception as exc:
            logger.error(f"Failed to train {name}: {exc}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 6G-Cybersecurity-AI models")
    parser.add_argument(
        "--model",
        choices=list(AVAILABLE_MODELS) + ["all"],
        default="all",
        help="Model to train (default: all)",
    )
    parser.add_argument(
        "--data",
        default=SAMPLE_TEST_PATH,
        help="Path to input CSV file",
    )
    args = parser.parse_args()

    df = prepare_data(args.data)
    if args.model == "all":
        train_all(df)
    else:
        train_model(args.model, df)
