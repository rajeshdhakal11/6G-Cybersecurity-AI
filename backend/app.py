#!/usr/bin/env python3
"""6G-Cybersecurity-AI — single backend entrypoint.

Run the API server:
    python backend/app.py

CLI usage:
    python backend/app.py train  --model rf  --data data/raw/KDDTrain+.csv
    python backend/app.py train  --model all --data data/raw/KDDTrain+.csv
    python backend/app.py predict --model rf  --data data/sample_test.csv
    python backend/app.py detect  --data data/sample_test.csv
    python backend/app.py stream  --model rf  --data data/raw/KDDTest+.csv
    python backend/app.py api    [--host 0.0.0.0] [--port 5000] [--debug]
"""

import argparse
import io
import json
import os
import sys
import csv as _csv
import datetime
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from flask import Flask, Blueprint, request, jsonify, Response
from flask_cors import CORS

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.config import (
    API_HOST, API_PORT, API_DEBUG,
    RF_MODEL_PATH, SVM_MODEL_PATH, LSTM_MODEL_PATH,
    CNN_MODEL_PATH, AUTOENCODER_MODEL_PATH,
    TARGET_COLUMN, AUTOENCODER_THRESHOLD, DATABASE_URL,
)
from src.preprocessing.clean_data import (
    handle_missing_values,
    binarize_labels,
    coerce_numeric_columns,
    NSL_KDD_COLUMNS,
    NSL_KDD_COLUMNS_WITH_DIFFICULTY,
)
from src.preprocessing.feature_engineering import engineer_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Prediction history store (in-memory + persisted as JSON) ──────────────────
HISTORY_FILE = os.path.join(ROOT_DIR, "data", "processed", "history.json")
HISTORY_BACKEND = "json"


def _get_database_name() -> str:
    if not DATABASE_URL:
        return ""
    try:
        parsed = urlparse(DATABASE_URL)
        return parsed.path.lstrip("/")
    except Exception:
        return ""


def _load_history_json() -> list:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_history_json(history: list) -> None:
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f)


def _get_db_conn():
    import psycopg2
    return psycopg2.connect(DATABASE_URL)


def _init_history_store() -> None:
    global HISTORY_BACKEND
    if not DATABASE_URL:
        HISTORY_BACKEND = "json"
        logger.info("History backend: json")
        return

    try:
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        pk BIGSERIAL PRIMARY KEY,
                        id TEXT UNIQUE,
                        model TEXT NOT NULL,
                        filename TEXT,
                        total INTEGER NOT NULL,
                        attacks INTEGER NOT NULL,
                        normal INTEGER NOT NULL,
                        timestamp TEXT,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    """
                )
        HISTORY_BACKEND = "postgres"
        logger.info("History backend: postgres")
    except Exception as exc:
        HISTORY_BACKEND = "json"
        logger.warning("Postgres history unavailable (%s). Falling back to JSON.", exc)


def _load_history() -> list:
    if HISTORY_BACKEND == "postgres":
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, model, filename, total, attacks, normal, timestamp
                        FROM prediction_history
                        ORDER BY created_at DESC
                        LIMIT 200;
                        """
                    )
                    rows = cur.fetchall()
                    return [
                        {
                            "id": r[0],
                            "model": r[1],
                            "filename": r[2],
                            "total": int(r[3]),
                            "attacks": int(r[4]),
                            "normal": int(r[5]),
                            "timestamp": r[6],
                        }
                        for r in rows
                    ]
        except Exception as exc:
            logger.warning("Failed to load history from Postgres (%s). Returning JSON fallback.", exc)
            return _load_history_json()
    return _load_history_json()


def _save_history(history: list) -> None:
    if HISTORY_BACKEND == "postgres":
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    if not history:
                        cur.execute("DELETE FROM prediction_history;")
                        return
                    cur.execute("DELETE FROM prediction_history;")
                    for entry in history[:200]:
                        cur.execute(
                            """
                            INSERT INTO prediction_history (id, model, filename, total, attacks, normal, timestamp)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (id) DO NOTHING;
                            """,
                            (
                                entry.get("id"),
                                entry.get("model"),
                                entry.get("filename"),
                                int(entry.get("total", 0)),
                                int(entry.get("attacks", 0)),
                                int(entry.get("normal", 0)),
                                entry.get("timestamp"),
                            ),
                        )
            return
        except Exception as exc:
            logger.warning("Failed to save history to Postgres (%s). Saving JSON instead.", exc)
    _save_history_json(history)


def _append_history(entry: dict) -> None:
    if HISTORY_BACKEND == "postgres":
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO prediction_history (id, model, filename, total, attacks, normal, timestamp)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO NOTHING;
                        """,
                        (
                            entry.get("id"),
                            entry.get("model"),
                            entry.get("filename"),
                            int(entry.get("total", 0)),
                            int(entry.get("attacks", 0)),
                            int(entry.get("normal", 0)),
                            entry.get("timestamp"),
                        ),
                    )
                    cur.execute(
                        """
                        DELETE FROM prediction_history
                        WHERE pk IN (
                            SELECT pk
                            FROM prediction_history
                            ORDER BY created_at DESC
                            OFFSET 200
                        );
                        """
                    )
            return
        except Exception as exc:
            logger.warning("Failed to append history to Postgres (%s). Falling back to JSON append.", exc)
    history = _load_history()
    history.insert(0, entry)
    history = history[:200]  # keep last 200
    _save_history(history)

# ── Model registry ────────────────────────────────────────────────────────────
_MODEL_REGISTRY = {
    "rf":          RF_MODEL_PATH,
    "svm":         SVM_MODEL_PATH,
    "lstm":        LSTM_MODEL_PATH,
    "cnn":         CNN_MODEL_PATH,
    "autoencoder": AUTOENCODER_MODEL_PATH,
}

ALLOWED_EXTENSIONS = {"csv"}


# ── Model loader (cached) ─────────────────────────────────────────────────────
class ModelLoader:
    def __init__(self):
        self._cache: dict = {}

    def list_available(self) -> list:
        return [k for k, v in _MODEL_REGISTRY.items() if os.path.exists(v) and os.path.getsize(v) > 0]

    def load(self, model_type: str):
        if model_type in self._cache:
            return self._cache[model_type]

        path = _MODEL_REGISTRY.get(model_type)
        if path is None:
            raise ValueError(f"Unknown model type: {model_type}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}. Train it first.")
        if os.path.getsize(path) == 0:
            raise ValueError(f"Model file is empty: {path}. Retrain the {model_type} model.")

        if path.endswith(".pkl"):
            import joblib
            model = joblib.load(path)
        elif path.endswith((".h5", ".keras")):
            from tensorflow import keras
            model = keras.models.load_model(path, compile=False)
        else:
            raise ValueError(f"Unsupported model file format: {path}")

        logger.info(f"Loaded {model_type} model from {path}")
        self._cache[model_type] = model
        return model

    def _prepare(self, df: pd.DataFrame) -> tuple:
        df = coerce_numeric_columns(df.copy())
        df = handle_missing_values(df)
        df = engineer_features(df)
        try:
            # Lazy import avoids requiring sklearn/scipy during API bootstrap.
            from src.preprocessing.normalize import apply_scaler
            df = apply_scaler(df)
        except FileNotFoundError:
            logger.warning("Scaler not found — using unscaled features")
        feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
        X = df[feature_cols].select_dtypes(include=[np.number]).values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return df, X

    def predict(self, df: pd.DataFrame, model_type: str = "rf") -> pd.DataFrame:
        model = self.load(model_type)
        result_df, X = self._prepare(df)

        if model_type == "lstm":
            X_in = X.reshape((X.shape[0], 1, X.shape[1]))
            probs = model.predict(X_in, verbose=0).flatten()
            probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
            preds = (probs > 0.5).astype(int)
        elif model_type == "cnn":
            X_in = X.reshape((X.shape[0], X.shape[1], 1))
            probs = model.predict(X_in, verbose=0).flatten()
            probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
            preds = (probs > 0.5).astype(int)
        elif model_type == "autoencoder":
            recon = model.predict(X, verbose=0)
            probs = np.mean(np.power(X - recon, 2), axis=1)
            probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            preds = (probs > AUTOENCODER_THRESHOLD).astype(int)
        else:
            if hasattr(model, "feature_names_in_"):
                numeric_cols = [
                    c for c in result_df.columns
                    if c != TARGET_COLUMN and pd.api.types.is_numeric_dtype(result_df[c])
                ]
                X_df = result_df[numeric_cols].copy()
                train_cols = list(model.feature_names_in_)
                for col in train_cols:
                    if col not in X_df.columns:
                        X_df[col] = 0
                X_df = X_df[train_cols]

                preds = model.predict(X_df)
                probs = (
                    model.predict_proba(X_df)[:, 1]
                    if hasattr(model, "predict_proba")
                    else preds.astype(float)
                )
            else:
                preds = model.predict(X)
                probs = (
                    model.predict_proba(X)[:, 1]
                    if hasattr(model, "predict_proba")
                    else preds.astype(float)
                )
            probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)

        result_df = result_df.copy()
        result_df["prediction"] = preds
        result_df["confidence"] = np.round(probs, 4)
        result_df["label"] = result_df["prediction"].map({0: "normal", 1: "attack"})
        return result_df

    def anomaly_detect(self, df: pd.DataFrame) -> dict:
        model = self.load("autoencoder")
        _, X = self._prepare(df)
        from src.detection.anomaly_detection import detect_with_autoencoder
        return detect_with_autoencoder(model, X)


# Shared loader instance
loader = ModelLoader()


# ── Flask routes ──────────────────────────────────────────────────────────────
api_bp = Blueprint("api", __name__, url_prefix="/api")


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _read_uploaded_csv(file_storage) -> pd.DataFrame:
    """Read uploaded CSV and support headerless NSL-KDD files."""
    content = file_storage.stream.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(content))

    if TARGET_COLUMN not in df.columns:
        if len(df.columns) == len(NSL_KDD_COLUMNS):
            return pd.read_csv(io.StringIO(content), header=None, names=NSL_KDD_COLUMNS)
        if len(df.columns) == len(NSL_KDD_COLUMNS_WITH_DIFFICULTY):
            parsed = pd.read_csv(io.StringIO(content), header=None, names=NSL_KDD_COLUMNS_WITH_DIFFICULTY)
            return parsed.drop(columns=["difficulty"])

    return df


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "6G Cybersecurity AI API is running",
        "history_backend": HISTORY_BACKEND,
        "database_name": _get_database_name() if HISTORY_BACKEND == "postgres" else "",
    }), 200


@api_bp.route("/models", methods=["GET"])
def list_models():
    return jsonify({"available_models": loader.list_available()}), 200


@api_bp.route("/predict", methods=["POST"])
def predict():
    model_type = request.args.get("model", "rf")
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing CSV file"}), 400

    try:
        df = _read_uploaded_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 422

    try:
        results = loader.predict(df, model_type=model_type)
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        return jsonify({"error": str(exc)}), 500

    summary = {
        "total":   len(results),
        "attacks": int((results["prediction"] == 1).sum()),
        "normal":  int((results["prediction"] == 0).sum()),
        "records": results[["prediction", "confidence", "label"]].to_dict(orient="records"),
    }

    # Save to history
    _append_history({
        "id":        datetime.datetime.now().isoformat(),
        "model":     model_type,
        "filename":  file.filename,
        "total":     summary["total"],
        "attacks":   summary["attacks"],
        "normal":    summary["normal"],
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    return jsonify(summary), 200


@api_bp.route("/detect/anomaly", methods=["POST"])
def detect_anomaly():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing CSV file"}), 400

    try:
        df = _read_uploaded_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 422

    try:
        result = loader.anomaly_detect(df)
    except Exception as exc:
        logger.error(f"Anomaly detection error: {exc}")
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "anomaly_count":   result["anomaly_count"],
        "anomaly_ratio":   round(result["anomaly_ratio"], 4),
        "threshold":       round(result["threshold"], 6),
        "anomaly_indices": result["anomaly_indices"][:50],
    }), 200


@api_bp.route("/stream", methods=["GET"])
def stream():
    """Server-Sent Events: real-time row-by-row detection.

    Query params:
        model    – rf | svm | lstm | cnn  (default: rf)
        data     – path to CSV relative to project root
        interval – seconds between events  (default: 0.3)
        max_rows – max rows to stream      (default: 50)
    """
    from src.detection.realtime import stream_generator

    model_type = request.args.get("model", "rf")
    data_path  = request.args.get("data", "data/sample_test.csv")
    interval   = float(request.args.get("interval", 0.3))
    max_rows   = int(request.args.get("max_rows", 50))

    if not os.path.isabs(data_path):
        data_path = os.path.join(ROOT_DIR, data_path)

    if not os.path.exists(data_path):
        return jsonify({"error": f"File not found: {data_path}"}), 404

    return Response(
        stream_generator(data_path, model_type=model_type, interval=interval, max_rows=max_rows),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api_bp.route("/evaluate", methods=["POST"])
def evaluate():
    """Evaluate a model against a labelled CSV.

    Query params: model (default: rf)
    Body: CSV file upload with a 'label' column (normal/attack or 0/1)
    Returns: accuracy, precision, recall, f1, confusion matrix
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    model_type = request.args.get("model", "rf")
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing CSV file"}), 400

    try:
        df = _read_uploaded_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 422

    true_col = None
    for col in ["label", "class", "target", "attack_type"]:
        if col in df.columns:
            true_col = col
            break

    if true_col is None:
        return jsonify({"error": "CSV must include one of: label, class, target, attack_type"}), 422

    try:
        results = loader.predict(df, model_type=model_type)
    except Exception as exc:
        logger.error(f"Evaluate prediction error: {exc}")
        return jsonify({"error": str(exc)}), 500

    y_true_raw = df[true_col]
    if y_true_raw.dtype == object:
        y_true = (y_true_raw.astype(str).str.strip().str.lower() != "normal").astype(int)
    else:
        y_true = pd.to_numeric(y_true_raw, errors="coerce").fillna(0).astype(int)

    y_pred = results["prediction"].astype(int)

    cm = confusion_matrix(y_true, y_pred).tolist()
    metrics = {
        "model":     model_type,
        "total":     len(y_true),
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm,
        "attacks_actual":   int(y_true.sum()),
        "attacks_predicted": int(y_pred.sum()),
    }
    return jsonify(metrics), 200


@api_bp.route("/history", methods=["GET"])
def get_history():
    return jsonify({"history": _load_history()}), 200


@api_bp.route("/history", methods=["DELETE"])
def clear_history():
    _save_history([])
    return jsonify({"status": "cleared"}), 200


@api_bp.route("/export", methods=["POST"])
def export_csv():
    """Re-run prediction and return results as a downloadable CSV."""
    model_type = request.args.get("model", "rf")
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing CSV file"}), 400

    try:
        df = _read_uploaded_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 422

    try:
        results = loader.predict(df, model_type=model_type)
    except Exception as exc:
        logger.error(f"Export prediction error: {exc}")
        return jsonify({"error": str(exc)}), 500

    out = io.StringIO()
    results[["prediction", "confidence", "label"]].to_csv(out, index=False)
    out.seek(0)
    fname = f"results_{model_type}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


# ── App factory ───────────────────────────────────────────────────────────────
def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    _init_history_store()
    app.register_blueprint(api_bp)
    logger.info("Routes: /api/health /api/models /api/predict /api/evaluate /api/history /api/export /api/stream")
    return app


# ── CLI commands ──────────────────────────────────────────────────────────────
def cmd_train(args: argparse.Namespace) -> None:
    from src.models.train import prepare_data, train_model, train_all
    df = prepare_data(args.data)
    if args.model == "all":
        train_all(df)
    else:
        train_model(args.model, df)


def cmd_predict(args: argparse.Namespace) -> None:
    from src.detection.predict import predict_from_file
    results = predict_from_file(args.data, model_type=args.model)
    print(results[["prediction", "confidence", "label"]].to_string(index=False))


def cmd_detect(args: argparse.Namespace) -> None:
    from src.detection.anomaly_detection import detect_with_autoencoder
    from src.preprocessing.clean_data import clean_pipeline
    from src.preprocessing.feature_engineering import engineer_features
    from src.preprocessing.normalize import normalize_pipeline
    df = clean_pipeline(args.data)
    df = engineer_features(df)
    df = normalize_pipeline(df)
    results = detect_with_autoencoder(df)
    print(json.dumps(results, indent=2, default=str))


def cmd_stream(args: argparse.Namespace) -> None:
    from src.detection.realtime import stream_from_file
    stream_from_file(args.data, model_type=args.model, interval=args.interval, max_rows=args.max_rows)


def cmd_api(args: argparse.Namespace) -> None:
    app = create_app()
    host  = args.host  or API_HOST
    port  = args.port  or API_PORT
    debug = args.debug or API_DEBUG
    logger.info("Starting API on %s:%s (debug=%s)", host, port, debug)
    app.run(host=host, port=port, debug=debug)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="6G-Cybersecurity-AI backend")
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="Train one or all models")
    p_train.add_argument("--model", choices=["rf", "svm", "lstm", "cnn", "autoencoder", "all"],
                         default="all")
    p_train.add_argument("--data", required=True)

    # predict
    p_pred = sub.add_parser("predict", help="Run predictions on a CSV file")
    p_pred.add_argument("--model", choices=["rf", "svm", "lstm", "cnn", "autoencoder"], default="rf")
    p_pred.add_argument("--data", required=True)

    # detect
    p_det = sub.add_parser("detect", help="Anomaly detection via Autoencoder")
    p_det.add_argument("--data", required=True)

    # stream
    p_stream = sub.add_parser("stream", help="Real-time row-by-row detection")
    p_stream.add_argument("--model", choices=["rf", "svm", "lstm", "cnn"], default="rf")
    p_stream.add_argument("--data", required=True)
    p_stream.add_argument("--interval", type=float, default=0.3)
    p_stream.add_argument("--max-rows", type=int, default=50, dest="max_rows")

    # api
    p_api = sub.add_parser("api", help="Start the Flask REST API")
    p_api.add_argument("--host", default=None)
    p_api.add_argument("--port", type=int, default=None)
    p_api.add_argument("--debug", action="store_true")

    return parser


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        # No subcommand → start the API server directly
        app = create_app()
        logger.info("Starting API on %s:%s", API_HOST, API_PORT)
        app.run(host=API_HOST, port=API_PORT, debug=API_DEBUG)
    else:
        dispatch = {
            "train":   cmd_train,
            "predict": cmd_predict,
            "detect":  cmd_detect,
            "stream":  cmd_stream,
            "api":     cmd_api,
        }
        dispatch[args.command](args)
