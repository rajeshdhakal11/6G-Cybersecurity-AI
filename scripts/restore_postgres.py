#!/usr/bin/env python3
"""Restore prediction_history table from JSON backup.

Usage:
  set DATABASE_URL=postgresql://user:pass@host:5432/db
  python scripts/restore_postgres.py --input backups/history_backup.json --truncate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restore prediction_history table from JSON")
    parser.add_argument("--input", required=True, help="Path to JSON backup file")
    parser.add_argument("--truncate", action="store_true", help="Delete existing rows before restore")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        print("DATABASE_URL is not set")
        return 1

    backup_path = Path(args.input)
    if not backup_path.exists():
        print(f"Backup file not found: {backup_path}")
        return 2

    try:
        payload = json.loads(backup_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Failed to read backup file: {exc}")
        return 3

    try:
        with psycopg2.connect(database_url) as conn:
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
                if args.truncate:
                    cur.execute("DELETE FROM prediction_history;")

                for entry in payload:
                    cur.execute(
                        """
                        INSERT INTO prediction_history (id, model, filename, total, attacks, normal, timestamp)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE
                        SET model = EXCLUDED.model,
                            filename = EXCLUDED.filename,
                            total = EXCLUDED.total,
                            attacks = EXCLUDED.attacks,
                            normal = EXCLUDED.normal,
                            timestamp = EXCLUDED.timestamp;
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
    except Exception as exc:
        print(f"Restore failed: {exc}")
        return 4

    print(f"Restore complete: {len(payload)} rows processed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
