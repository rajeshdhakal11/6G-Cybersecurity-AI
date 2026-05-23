# 6G Cybersecurity AI

An AI-powered network intrusion detection system designed for next-generation 6G networks. Uses classical ML and deep learning models to classify and detect network attacks in real time.

---

## Project Structure

```
6G-Cybersecurity-AI/
├── data/                   # Datasets (NSL-KDD, CICIDS)
├── notebooks/              # EDA, training & evaluation notebooks
├── src/                    # Core Python source
│   ├── preprocessing/      # Cleaning, feature engineering, normalization
│   ├── models/             # RF, SVM, LSTM, CNN, Autoencoder
│   ├── detection/          # Prediction & anomaly detection
│   ├── evaluation/         # Metrics & confusion matrix
│   ├── visualization/      # Plot helpers
│   ├── utils/              # Logger & helpers
│   └── config.py           # Central configuration
├── api/                    # Flask REST API
├── frontend/               # React dashboard
├── models/                 # Saved trained model files
├── results/                # Reports, graphs, logs
├── tests/                  # Unit tests
├── requirements.txt
└── run.py                  # Main CLI entry point
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your dataset
Place your NSL-KDD or CICIDS CSV file in `data/raw/`.

### 3. Train models
```bash
# Train all models
python run.py train --model all --data data/raw/your_dataset.csv

# Train a specific model
python run.py train --model rf --data data/raw/your_dataset.csv
```

Available models: `rf` | `svm` | `lstm` | `cnn` | `autoencoder`

### 4. Run predictions
```bash
python run.py predict --model rf --data data/sample_test.csv
```

### 5. Start the API
```bash
python run.py api
# API available at http://localhost:5000
```

### 5.1 Optional: Enable PostgreSQL for Prediction History

By default, prediction history is saved to `data/processed/history.json`.

To use PostgreSQL instead, set `DATABASE_URL` before starting the API:

```bash
# PowerShell
$env:DATABASE_URL="postgresql://ids_user:ids_pass@localhost:5432/ids_db"
python scripts/init_postgres.py
python run.py api
```

The API health endpoint now reports active history storage backend:

```bash
GET /api/health
```

Example response fields include `status`, `history_backend` (`postgres` or `json`), and `database_name` (when PostgreSQL is active).

With Docker Compose, PostgreSQL is included automatically:

```bash
docker compose up --build
```

### 6. Anomaly detection
```bash
python run.py detect --data data/sample_test.csv
```

---

## API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | `/api/health`         | Health check                       |
| GET    | `/api/models`         | List available trained models      |
| POST   | `/api/predict`        | Predict from uploaded CSV          |
| POST   | `/api/detect/anomaly` | Autoencoder anomaly detection      |

**Predict example:**
```bash
curl -X POST "http://localhost:5000/api/predict?model=rf" \
     -F "file=@data/sample_test.csv"
```

---

## Models

| Model        | Type              | Use Case                          |
|--------------|-------------------|-----------------------------------|
| Random Forest | Ensemble          | Fast, interpretable classification |
| SVM          | Kernel method     | High-accuracy binary classification|
| LSTM         | Recurrent DL      | Sequential / temporal patterns     |
| CNN          | Convolutional DL  | Feature extraction from tabular data|
| Autoencoder  | Unsupervised DL   | Anomaly / zero-day detection       |

---

## Frontend (React)

```bash
cd frontend
npm install
npm start
# Dashboard at http://localhost:3000
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src
```

---

## Real Deployment

### Option A: Production Docker Compose (recommended first)

Use the production compose file at [deployment/docker/docker-compose.prod.yml](deployment/docker/docker-compose.prod.yml).

```bash
docker compose -f deployment/docker/docker-compose.prod.yml up --build -d
```

This starts:
- `postgres` (persistent DB)
- `backend` (Gunicorn on port 5000 internally)
- `frontend` (Nginx on `http://localhost:3000`)

Stop services:

```bash
docker compose -f deployment/docker/docker-compose.prod.yml down
```

### Option A.1: HTTPS Reverse Proxy (TLS)

Use [deployment/docker/docker-compose.prod.https.yml](deployment/docker/docker-compose.prod.https.yml) with the Nginx edge proxy config at [deployment/docker/reverse-proxy/nginx.conf](deployment/docker/reverse-proxy/nginx.conf).

1. Place TLS certificate files in [deployment/docker/certs](deployment/docker/certs):
     - `fullchain.pem`
     - `privkey.pem`
2. Start HTTPS stack:

```bash
docker compose --env-file deployment/docker/.env.production -f deployment/docker/docker-compose.prod.https.yml up --build -d
```

### Option A.2: Environment-Specific Config

Use:
- [deployment/docker/.env.staging](deployment/docker/.env.staging)
- [deployment/docker/.env.production](deployment/docker/.env.production)

Run staging:

```bash
docker compose --env-file deployment/docker/.env.staging -f deployment/docker/docker-compose.prod.yml up --build -d
```

Run production:

```bash
docker compose --env-file deployment/docker/.env.production -f deployment/docker/docker-compose.prod.yml up --build -d
```

### Option B: Kubernetes

Apply the manifest at [deployment/kubernetes/deployment.yaml](deployment/kubernetes/deployment.yaml).

```bash
kubectl apply -f deployment/kubernetes/deployment.yaml
```

Before applying, update these image values in the file:
- `your-dockerhub-user/ids-backend:latest`
- `your-dockerhub-user/ids-frontend:latest`

Then build and push your images:

```bash
docker build -t your-dockerhub-user/ids-backend:latest .
docker build -t your-dockerhub-user/ids-frontend:latest ./frontend
docker push your-dockerhub-user/ids-backend:latest
docker push your-dockerhub-user/ids-frontend:latest
```

### Database Backup and Restore

Scripts:
- [scripts/backup_postgres.py](scripts/backup_postgres.py)
- [scripts/restore_postgres.py](scripts/restore_postgres.py)

Backup:

```bash
# PowerShell
$env:DATABASE_URL="postgresql://ids_user:ids_pass@localhost:5432/ids_db"
python scripts/backup_postgres.py --output backups/history_backup.json
```

Restore:

```bash
# PowerShell
$env:DATABASE_URL="postgresql://ids_user:ids_pass@localhost:5432/ids_db"
python scripts/restore_postgres.py --input backups/history_backup.json --truncate
```

---

## Datasets

- **NSL-KDD**: https://www.unb.ca/cic/datasets/nsl.html
- **CICIDS 2017/2018**: https://www.unb.ca/cic/datasets/ids-2017.html

Place downloaded CSV files in `data/raw/`.

---

## License

MIT
