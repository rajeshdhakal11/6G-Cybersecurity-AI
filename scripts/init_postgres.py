#!/usr/bin/env python3
"""Initialize PostgreSQL tables used by the API.

Usage (PowerShell):
  $env:DATABASE_URL="postgresql://ids_user:ids_pass@localhost:5432/ids_db"
  python scripts/init_postgres.py
"""

import os
import sys

import psycopg2


def main() -> int:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        print("DATABASE_URL is not set")
        return 1

    create_sql = """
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

    try:
        with psycopg2.connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(create_sql)
        print("PostgreSQL initialized: prediction_history table is ready")
        return 0
    except Exception as exc:
        print(f"Failed to initialize PostgreSQL: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
