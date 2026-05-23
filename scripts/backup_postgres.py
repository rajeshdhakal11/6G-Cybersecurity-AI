#!/usr/bin/env python3
"""Backup prediction_history table from PostgreSQL to JSON.

Usage:
  set DATABASE_URL=postgresql://user:pass@host:5432/db
  python scripts/backup_postgres.py --output backups/history_backup.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import psycopg2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backup prediction_history table to JSON")
    parser.add_argument("--output", default="", help="Output file path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        print("DATABASE_URL is not set")
        return 1

    output = args.output.strip() or f"backups/history_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with psycopg2.connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, model, filename, total, attacks, normal, timestamp, created_at
                    FROM prediction_history
                    ORDER BY created_at DESC;
                    """
                )
                rows = cur.fetchall()
    except Exception as exc:
        print(f"Backup failed while reading database: {exc}")
        return 2

    payload = [
        {
            "id": row[0],
            "model": row[1],
            "filename": row[2],
            "total": int(row[3]),
            "attacks": int(row[4]),
            "normal": int(row[5]),
            "timestamp": row[6],
            "created_at": row[7].isoformat() if row[7] else None,
        }
        for row in rows
    ]

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Backup complete: {output_path} ({len(payload)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
