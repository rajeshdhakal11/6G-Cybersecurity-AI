import os

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SAMPLE_TEST_PATH   = os.path.join(BASE_DIR, "data", "sample_test.csv")

MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR    = os.path.join(RESULTS_DIR, "logs")
GRAPHS_DIR  = os.path.join(RESULTS_DIR, "graphs")
REPORTS_DIR = os.path.join(RESULTS_DIR, "reports")

# ─── Model Save Paths ─────────────────────────────────────────────────────────
RF_MODEL_PATH          = os.path.join(MODELS_DIR, "rf_model.pkl")
SVM_MODEL_PATH         = os.path.join(MODELS_DIR, "svm_model.pkl")
LSTM_MODEL_PATH        = os.path.join(MODELS_DIR, "lstm_model.h5")
CNN_MODEL_PATH         = os.path.join(MODELS_DIR, "cnn_model.h5")
AUTOENCODER_MODEL_PATH = os.path.join(MODELS_DIR, "autoencoder.h5")

# ─── Dataset Settings ─────────────────────────────────────────────────────────
TARGET_COLUMN   = "label"
TEST_SIZE       = 0.2
RANDOM_STATE    = 42

LABEL_NORMAL    = "normal"
LABEL_ATTACK    = "attack"

# ─── Model Hyperparameters ────────────────────────────────────────────────────
RF_N_ESTIMATORS   = 100
SVM_KERNEL        = "rbf"
SVM_C             = 1.0

LSTM_UNITS        = 128
LSTM_DROPOUT      = 0.2
LSTM_EPOCHS       = 50
LSTM_BATCH_SIZE   = 64

CNN_FILTERS       = 64
CNN_KERNEL_SIZE   = 3
CNN_EPOCHS        = 50
CNN_BATCH_SIZE    = 64

AUTOENCODER_ENCODING_DIM = 32
AUTOENCODER_EPOCHS       = 50
AUTOENCODER_BATCH_SIZE   = 256
AUTOENCODER_THRESHOLD    = 0.05

# ─── API Settings ─────────────────────────────────────────────────────────────
API_HOST  = "0.0.0.0"
API_PORT  = 5000
API_DEBUG = False
DATABASE_URL = os.getenv("DATABASE_URL", "")

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = os.path.join(LOGS_DIR, "app.log")

# ─── Feature Columns (NSL-KDD) ────────────────────────────────────────────────
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
