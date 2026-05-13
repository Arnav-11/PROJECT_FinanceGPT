"""
predict.py
----------
Prediction using BiLSTM+Transformer model only — no sklearn ML models.

Fallback chain (both are deep learning):
  1. Per-symbol model  (ml_models/models/lstm_model_TCS_NS.keras)  ← most accurate
  2. General model     (ml_models/lstm_model_general.keras)         ← trained on all stocks

Changes:
  - Added perturbation-based feature importance (top_features) for explainability
  - Added model_accuracy field showing stored test-set accuracy
  - Added raw_prob_up field for frontend use
  - Conviction thresholds adjusted: generalized model uses tighter bands
    since it tends to output near-50% probabilities for unseen stocks
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_models.feature_engineering import create_features, FEATURE_COLS, SECTOR_MAP
from ml_models.dataset_loader import download_data
from ml_models.lstm_model import AttentionLayer, TransformerBlock
from stocks_list import INDIAN_STOCKS

# ── Paths ──────────────────────────────────────────────────────────────────────
LSTM_GENERAL_PATH    = os.path.join("ml_models", "lstm_model_general.keras")
LSTM_SCALER_PATH     = os.path.join("ml_models", "lstm_scaler_general.pkl")
LSTM_SYMBOL_DIR      = os.path.join("ml_models", "models")
ACCURACY_STORE_PATH  = os.path.join("ml_models", "model_accuracies.json")

SEQUENCE_LENGTH = 60

CUSTOM_OBJECTS = {
    "AttentionLayer":   AttentionLayer,
    "TransformerBlock": TransformerBlock,
}

# ── Accuracy store helpers ─────────────────────────────────────────────────────

def _load_accuracy_store() -> dict:
    """Load saved test-set accuracies from JSON file."""
    if os.path.exists(ACCURACY_STORE_PATH):
        try:
            with open(ACCURACY_STORE_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_model_accuracy(symbol_or_key: str, accuracy: float):
    """
    Call this from train_model.py after training to persist accuracy.
    symbol_or_key: use "general" for the generalized model, or "TCS.NS" etc.
    """
    store = _load_accuracy_store()
    store[symbol_or_key] = round(float(accuracy) * 100, 2)
    os.makedirs("ml_models", exist_ok=True)
    with open(ACCURACY_STORE_PATH, "w") as f:
        json.dump(store, f, indent=2)


def _get_accuracy(symbol: str, model_type: str) -> float | None:
    """Return stored test-set accuracy % for this symbol or general model."""
    store = _load_accuracy_store()
    if model_type == "bilstm-transformer-per-symbol" and symbol in store:
        return store[symbol]
    if "general" in store:
        return store["general"]
    return None


# ── Model loader ──────────────────────────────────────────────────────────────

def _get_model(symbol: str) -> tuple:
    """
    Returns (model, scaler, model_type_string).
    Tries per-symbol → general model, raises if neither found.
    """
    sym_model_path  = os.path.join(LSTM_SYMBOL_DIR, f"lstm_model_{symbol.replace('.', '_')}.keras")
    sym_scaler_path = os.path.join(LSTM_SYMBOL_DIR, f"lstm_scaler_{symbol.replace('.', '_')}.pkl")

    if os.path.exists(sym_model_path) and os.path.exists(sym_scaler_path):
        model  = tf.keras.models.load_model(sym_model_path, custom_objects=CUSTOM_OBJECTS)
        scaler = joblib.load(sym_scaler_path)
        return model, scaler, "bilstm-transformer-per-symbol"

    if os.path.exists(LSTM_GENERAL_PATH) and os.path.exists(LSTM_SCALER_PATH):
        model  = tf.keras.models.load_model(LSTM_GENERAL_PATH, custom_objects=CUSTOM_OBJECTS)
        scaler = joblib.load(LSTM_SCALER_PATH)
        return model, scaler, "bilstm-transformer-generalized"

    raise FileNotFoundError(
        "No model found. Train one first:\n"
        "  python -m ml_models.lstm_model                    (general)\n"
        "  python -m ml_models.lstm_model --symbol TCS.NS    (per-symbol)\n"
        "  POST /ml/train/{symbol} via the API"
    )


def _load_df(symbol: str) -> pd.DataFrame:
    """Load and feature-engineer the CSV for a symbol."""
    file_path = os.path.join("data_storage", symbol.replace(".", "_") + ".csv")
    if not os.path.exists(file_path):
        try:
            download_data(symbol, period="2y")
        except Exception as e:
            raise FileNotFoundError(f"Could not download data for '{symbol}': {e}")

    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    else:
        df.columns = [str(c).strip().split(" ")[0] for c in df.columns]
    df.dropna(how="all", inplace=True)

    sector_id = 0
    for s in INDIAN_STOCKS:
        if s["symbol"] == symbol:
            sector_id = SECTOR_MAP.get(s["sector"], 0)
            break

    df = create_features(df, sector_id=sector_id)
    if len(df) == 0:
        raise ValueError(f"Not enough data for '{symbol}' after feature engineering.")
    return df


# ── Feature importance via perturbation ───────────────────────────────────────

def _compute_feature_importance(
    model,
    X_input: np.ndarray,
    base_prob: float,
    n_top: int = 8,
) -> list[dict]:
    """
    Perturbation-based feature importance.

    For each feature column, we replace its values in the sequence with the
    feature's mean (i.e. zero out its signal) and measure how much the model's
    output probability changes. Features that cause the biggest shift matter most.

    Parameters
    ----------
    model     : loaded Keras model
    X_input   : shape (1, SEQUENCE_LENGTH, n_features) — already scaled
    base_prob : float — baseline prob_up from the unperturbed input
    n_top     : how many top features to return

    Returns
    -------
    List of dicts sorted by |importance| descending:
      { "feature": str, "value": float (raw unscaled last value),
        "importance": float, "direction": "bullish"|"bearish"|"neutral" }
    """
    n_features = X_input.shape[2]
    importances = []

    # Mean of each feature across the sequence (used as "neutral" replacement)
    feature_means = X_input[0].mean(axis=0)   # shape: (n_features,)

    for i in range(n_features):
        perturbed = X_input.copy()
        perturbed[0, :, i] = feature_means[i]   # zero out this feature's signal
        perturbed_prob = float(model.predict(perturbed, verbose=0)[0][0])
        delta = base_prob - perturbed_prob       # positive → feature was pushing UP
        importances.append((i, delta))

    # Sort by absolute impact
    importances.sort(key=lambda x: abs(x[1]), reverse=True)
    top = importances[:n_top]

    results = []
    for feat_idx, delta in top:
        feat_name = FEATURE_COLS[feat_idx] if feat_idx < len(FEATURE_COLS) else f"feat_{feat_idx}"
        # Raw (unscaled) last value of this feature
        raw_val = float(X_input[0, -1, feat_idx])

        direction = "neutral"
        if delta > 0.005:
            direction = "bullish"
        elif delta < -0.005:
            direction = "bearish"

        results.append({
            "feature":    feat_name,
            "value":      round(raw_val, 6),
            "importance": round(float(delta), 6),
            "direction":  direction,
        })

    return results


# ── Main predict function ──────────────────────────────────────────────────────

def predict(symbol: str = "TCS.NS") -> dict:
    """
    Predict next-day direction for a symbol.

    Returns
    -------
    {
      "symbol":         str,
      "prediction":     "UP" | "DOWN",
      "confidence":     "72.3%",
      "conviction":     "HIGH" | "MEDIUM" | "LOW",
      "prob_up":        "72.3%",
      "prob_down":      "27.7%",
      "raw_prob_up":    0.723,          # float for frontend calculations
      "model_used":     str,
      "model_accuracy": "59.3%",        # stored test-set accuracy (or null)
      "top_features":   [               # perturbation-based importance
        { "feature": "RSI", "value": 42.3, "importance": 0.043, "direction": "bullish" },
        ...
      ]
    }
    """
    model, scaler, model_type = _get_model(symbol)
    df = _load_df(symbol)

    if len(df) < SEQUENCE_LENGTH:
        raise ValueError(
            f"Not enough data for '{symbol}'. Need at least {SEQUENCE_LENGTH} rows."
        )

    X_raw    = df[FEATURE_COLS].values[-SEQUENCE_LENGTH:]
    X_scaled = scaler.transform(X_raw)
    X_input  = X_scaled.reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLS))

    prob_up   = float(model.predict(X_input, verbose=0)[0][0])
    prob_down = 1.0 - prob_up
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    confidence = round(max(prob_up, prob_down) * 100, 1)

    # Conviction thresholds:
    # Generalized model tends to output near-50% for stocks it wasn't tuned on.
    # Per-symbol models are more decisive. Use different thresholds accordingly.
    if model_type == "bilstm-transformer-per-symbol":
        conviction = "HIGH" if confidence >= 70 else "MEDIUM" if confidence >= 58 else "LOW"
    else:
        # Generalized model: 55%+ is meaningful, 60%+ is high conviction
        conviction = "HIGH" if confidence >= 60 else "MEDIUM" if confidence >= 54 else "LOW"

    # Stored test-set accuracy (set during training)
    stored_accuracy = _get_accuracy(symbol, model_type)
    model_accuracy  = f"{stored_accuracy}%" if stored_accuracy is not None else None

    # Perturbation-based feature importance
    top_features = _compute_feature_importance(
        model    = model,
        X_input  = X_input,
        base_prob = prob_up,
        n_top    = 8,
    )

    return {
        "symbol":         symbol,
        "prediction":     direction,
        "confidence":     f"{confidence}%",
        "conviction":     conviction,
        "prob_up":        f"{round(prob_up * 100, 1)}%",
        "prob_down":      f"{round(prob_down * 100, 1)}%",
        "raw_prob_up":    round(prob_up, 6),
        "model_used":     model_type,
        "model_accuracy": model_accuracy,
        "top_features":   top_features,
    }


if __name__ == "__main__":
    import json as _json
    sym = sys.argv[1] if len(sys.argv) > 1 else "TCS.NS"
    print(_json.dumps(predict(sym), indent=2))