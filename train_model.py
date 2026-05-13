"""
train_model.py
--------------
Training entry point for the BiLSTM+Transformer model.
All sklearn ML models (RandomForest, GradientBoosting, LogisticRegression)
have been removed. This file is now a thin wrapper around lstm_model.py.

Two training modes:

1. GENERALIZED (default) — trains on ALL stocks combined.
   Produces  ml_models/lstm_model_general.keras
             ml_models/lstm_scaler_general.pkl

2. SYMBOL-SPECIFIC — trains on one stock only.
   Produces  ml_models/models/lstm_model_TCS_NS.keras
             ml_models/models/lstm_scaler_TCS_NS.pkl

Usage:
    # Train generalized model on all stocks
    python -m ml_models.train_model

    # Train per-symbol model for a specific stock
    python -m ml_models.train_model --symbol TCS.NS

    # Train per-symbol models for EVERY stock
    python -m ml_models.train_model --all-symbols

    # Download missing data before training
    python -m ml_models.train_model --download
"""

import os
import sys
import logging
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stocks_list import INDIAN_STOCKS
from ml_models.lstm_model import train as lstm_train, train_general as lstm_train_general
from ml_models.predict import save_model_accuracy   # ← NEW: persist accuracy for UI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def train_general(download_missing: bool = False) -> float:
    """
    Train the generalized BiLSTM+Transformer model on all available stocks.
    Returns test accuracy and saves it to model_accuracies.json.
    """
    accuracy = lstm_train_general(download_missing=download_missing)
    save_model_accuracy("general", accuracy)   # ← NEW
    log.info(f"Saved general model accuracy: {accuracy*100:.2f}%")
    return accuracy


def train(symbol: str = "TCS.NS", download: bool = False) -> float:
    """
    Train a per-symbol BiLSTM+Transformer model.
    Returns test accuracy and saves it to model_accuracies.json.
    """
    accuracy = lstm_train(symbol=symbol, download=download)
    save_model_accuracy(symbol, accuracy)       # ← NEW
    log.info(f"Saved {symbol} model accuracy: {accuracy*100:.2f}%")
    return accuracy


def train_all_symbols(download_missing: bool = False) -> dict:
    """
    Train per-symbol models for every stock in INDIAN_STOCKS.
    Returns dict of {symbol: accuracy}.
    """
    stocks  = [s for s in INDIAN_STOCKS if s["index"] != "INDEX"]
    results = {}

    log.info(f"=== Training per-symbol models for {len(stocks)} stocks ===")

    for i, stock in enumerate(stocks, 1):
        symbol = stock["symbol"]
        log.info(f"[{i}/{len(stocks)}] {symbol}")
        try:
            acc = train(symbol=symbol, download=download_missing)
            results[symbol] = round(acc, 4)
        except Exception as e:
            log.warning(f"  SKIP {symbol}: {e}")
            results[symbol] = None

    succeeded = sum(1 for v in results.values() if v is not None)
    avg_acc   = np.mean([v for v in results.values() if v is not None])
    log.info(f"\nDone. {succeeded}/{len(stocks)} models trained. Avg accuracy: {avg_acc:.4f}")

    return results


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BiLSTM+Transformer models")
    parser.add_argument("--symbol",      default=None,
                        help="Train per-symbol model for this ticker (e.g. TCS.NS)")
    parser.add_argument("--all-symbols", action="store_true",
                        help="Train per-symbol models for every stock")
    parser.add_argument("--download",    action="store_true",
                        help="Download missing data before training")
    args = parser.parse_args()

    if args.all_symbols:
        train_all_symbols(download_missing=args.download)
    elif args.symbol:
        train(symbol=args.symbol, download=args.download)
    else:
        train_general(download_missing=args.download)