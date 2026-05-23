# ── Backend image ─────────────────────────────────────────────────
FROM python:3.12-slim

WORKDIR /app

# Install system deps needed by some ML libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project (exclude frontend, node_modules, .venv, large data)
COPY src/        ./src/
COPY backend/    ./backend/
COPY run.py      ./run.py
COPY data/       ./data/
COPY models/     ./models/

ENV PYTHONUNBUFFERED=1

EXPOSE 5000

CMD ["gunicorn", "--workers", "2", "--threads", "4", "--timeout", "120", "--bind", "0.0.0.0:5000", "backend.wsgi:app"]
