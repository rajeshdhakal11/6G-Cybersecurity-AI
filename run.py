#!/usr/bin/env python3
"""Thin wrapper — delegates everything to backend/app.py.

Usage:
    python run.py                              # start API server
    python run.py api    [--host 0.0.0.0] [--port 5000] [--debug]
    python run.py train  --model rf  --data data/raw/KDDTrain+.csv
    python run.py predict --model rf --data data/sample_test.csv
    python run.py detect  --data data/sample_test.csv
    python run.py stream  --model rf --data data/raw/KDDTest+.csv
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from backend.app import build_parser, create_app, cmd_train, cmd_predict, cmd_detect, cmd_stream, cmd_api
from src.config import API_HOST, API_PORT, API_DEBUG


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        app = create_app()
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


if __name__ == "__main__":
    main()
