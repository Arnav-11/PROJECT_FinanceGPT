"""
advisor.py
----------
Conversational Portfolio Advisor using Hugging Face Inference Router.
Uses the CORRECT 2025 endpoint: router.huggingface.co/v1/chat/completions

Your existing HF_API_TOKEN works — no new signup needed.

Setup:
    pip install requests python-dotenv
    .env file:  HF_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx

    IMPORTANT — your token must have this permission:
    "Make calls to Inference Providers"
    Go to https://huggingface.co/settings/tokens → Edit token → enable that permission.

How HF Router works (2025):
    - Routes to fast backends: Cerebras, SambaNova, Fireworks (all free-tier)
    - Model format: "meta-llama/Llama-3.1-8B-Instruct:cerebras"
    - Free HF account gets monthly inference credits (~$2 worth)
    - PRO subscribers get more credits
"""

import os
import re
import json
import logging
import requests
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# ── Correct HF Router URL (2025) ──────────────────────────────────────────────
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"

# Models tried in order — fastest free backends first.
# Suffix after ":" = inference provider (Cerebras is fastest and free).
MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct:cerebras",    # Fastest, very cheap
    "meta-llama/Llama-3.3-70B-Instruct:cerebras",   # Better quality
    "meta-llama/Llama-3.1-8B-Instruct:sambanova",   # Fallback provider
    "Qwen/Qwen2.5-72B-Instruct:sambanova",          # Good quality fallback
    "meta-llama/Llama-3.2-3B-Instruct:cerebras",    # Smallest last resort
]

_sessions: dict = {}


# ── HF API call ───────────────────────────────────────────────────────────────

def _get_token() -> str:
    token = os.environ.get("HF_API_TOKEN", "").strip()
    if not token:
        raise EnvironmentError(
            "\n❌ HF_API_TOKEN not set in .env\n\n"
            "Add this line to your .env file:\n"
            "    HF_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx\n\n"
            "Find your token at: https://huggingface.co/settings/tokens\n"
            "Make sure it has 'Make calls to Inference Providers' permission.\n"
        )
    return token


def _call_hf(messages: list[dict], system_prompt: str, max_tokens: int = 600) -> str:
    """
    Call HF Router with fallback across providers.
    Only hard-fails on bad token or no internet.
    """
    token = _get_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type":  "application/json",
    }

    full_messages = [{"role": "system", "content": system_prompt}] + messages
    last_error = "No models attempted"

    for model in MODELS:
        payload = {
            "model":       model,
            "messages":    full_messages,
            "max_tokens":  max_tokens,
            "temperature": 0.7,
            "top_p":       0.9,
            "stream":      False,
        }

        try:
            log.info(f"Trying: {model}")
            resp = requests.post(HF_ROUTER_URL, headers=headers, json=payload, timeout=45)

            if resp.status_code == 200:
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                if text:
                    log.info(f"✓ Success — {model}")
                    return text
                last_error = f"Empty response from {model}"
                continue

            elif resp.status_code == 401:
                raise EnvironmentError(
                    "❌ HF_API_TOKEN is invalid or missing permissions.\n"
                    "Go to https://huggingface.co/settings/tokens\n"
                    "Edit your token and enable: 'Make calls to Inference Providers'"
                )

            elif resp.status_code in (402, 429):
                last_error = f"Rate limit / credits exhausted on {model} (HTTP {resp.status_code})"
                log.warning(f"⚠ {last_error}")
                continue

            elif resp.status_code in (422, 404):
                last_error = f"Model not available: {model} (HTTP {resp.status_code})"
                log.warning(f"⚠ {last_error}")
                continue

            else:
                last_error = f"HTTP {resp.status_code} from {model}: {resp.text[:200]}"
                log.warning(f"⚠ {last_error}")
                continue

        except EnvironmentError:
            raise

        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                "❌ Cannot connect to router.huggingface.co\n"
                "Check your internet connection."
            )

        except requests.exceptions.Timeout:
            last_error = f"Timeout on {model}"
            log.warning(f"⚠ {last_error}")
            continue

        except Exception as e:
            last_error = f"Error on {model}: {e}"
            log.warning(f"⚠ {last_error}")
            continue

    raise RuntimeError(
        f"All HF models failed. Last error: {last_error}\n\n"
        "Most likely cause: free monthly credits exhausted.\n"
        "Check your usage at: https://huggingface.co/settings/billing\n"
        "Or verify your token has 'Make calls to Inference Providers' permission."
    )


# ── Safe service wrappers ─────────────────────────────────────────────────────

def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        log.debug(f"[{fn.__name__}] skipped: {e}")
        return {"error": str(e)}


def _analysis(symbol: str):
    from services.analysis import analyze_stock
    return analyze_stock(symbol)

def _portfolio():
    from services.portfolio import get_portfolio
    return get_portfolio()

def _predict(symbol: str):
    from ml_models.predict import predict
    return predict(symbol)

def _screener(filters: dict):
    from services.screener import run_screener
    return run_screener(**filters, limit=8)

def _sector_heatmap():
    from services.sector_analysis import get_sector_heatmap
    return get_sector_heatmap()

def _optimizer(symbols: list):
    from services.portfolio_optimizer import optimize_portfolio
    return optimize_portfolio(symbols=symbols)


# ── Symbol detection ──────────────────────────────────────────────────────────

SYMBOL_MAP = {
    "tcs":                "TCS.NS",
    "infosys":            "INFY.NS",
    "infy":               "INFY.NS",
    "wipro":              "WIPRO.NS",
    "hcltech":            "HCLTECH.NS",
    "hcl tech":           "HCLTECH.NS",
    "tech mahindra":      "TECHM.NS",
    "techm":              "TECHM.NS",
    "reliance":           "RELIANCE.NS",
    "hdfc bank":          "HDFCBANK.NS",
    "hdfcbank":           "HDFCBANK.NS",
    "hdfc":               "HDFCBANK.NS",
    "icici bank":         "ICICIBANK.NS",
    "icicibank":          "ICICIBANK.NS",
    "icici":              "ICICIBANK.NS",
    "sbi":                "SBIN.NS",
    "state bank":         "SBIN.NS",
    "axis bank":          "AXISBANK.NS",
    "axisbank":           "AXISBANK.NS",
    "kotak":              "KOTAKBANK.NS",
    "bajaj finance":      "BAJFINANCE.NS",
    "bajfinance":         "BAJFINANCE.NS",
    "asian paints":       "ASIANPAINT.NS",
    "maruti":             "MARUTI.NS",
    "maruti suzuki":      "MARUTI.NS",
    "larsen":             "LT.NS",
    "l&t":                "LT.NS",
    "titan":              "TITAN.NS",
    "sun pharma":         "SUNPHARMA.NS",
    "sunpharma":          "SUNPHARMA.NS",
    "itc":                "ITC.NS",
    "ongc":               "ONGC.NS",
    "ntpc":               "NTPC.NS",
    "tata steel":         "TATASTEEL.NS",
    "tatasteel":          "TATASTEEL.NS",
    "tata motors":        "TATAMOTORS.NS",
    "tatamotors":         "TATAMOTORS.NS",
    "hindustan unilever": "HINDUNILVR.NS",
    "hul":                "HINDUNILVR.NS",
    "bharti airtel":      "BHARTIARTL.NS",
    "airtel":             "BHARTIARTL.NS",
    "adani":              "ADANIENT.NS",
    "adani enterprises":  "ADANIENT.NS",
    "zomato":             "ZOMATO.NS",
    "paytm":              "PAYTM.NS",
    "nykaa":              "NYKAA.NS",
    "dmart":              "DMART.NS",
    "avenue supermarts":  "DMART.NS",
    "nestle":             "NESTLEIND.NS",
    "ultratech":          "ULTRACEMCO.NS",
    "divis":              "DIVISLAB.NS",
    "dr reddy":           "DRREDDY.NS",
    "cipla":              "CIPLA.NS",
}

INTENT_KEYWORDS = {
    "stock_analysis": [
        "analyse", "analyze", "analysis", "should i buy", "should i sell",
        "what about", "tell me about", "how is", "good buy", "good stock",
        "worth buying", "buy or sell", "stock price", "target",
    ],
    "portfolio_review": [
        "portfolio", "my holdings", "my stocks", "my investments",
        "how am i doing", "pnl", "profit", "loss", "returns",
        "my position", "overall", "performance",
    ],
    "comparison": [
        "compare", "vs", "versus", "better than", "difference between",
        "which is better", "which one should", "prefer",
    ],
    "screener": [
        "screen", "screener", "find stocks", "which stocks", "filter",
        "oversold", "overbought", "rsi below", "rsi above", "macd bullish",
        "suggest stocks", "recommend stocks", "strong buy", "best stocks",
        "top stocks",
    ],
    "sector": [
        "sector", "industry", "heatmap", "it sector", "banking sector",
        "pharma", "auto sector", "sector outlook", "sectors", "which sector",
    ],
    "prediction": [
        "predict", "prediction", "forecast", "next week", "tomorrow",
        "will it go up", "will it fall", "lstm", "next day", "direction",
        "outlook",
    ],
    "optimizer": [
        "optimize", "optimise", "allocation", "portfolio weights",
        "modern portfolio", "sharpe", "efficient frontier",
        "rebalance", "best allocation", "how to allocate", "diversify",
    ],
}

SCREENER_KEYWORDS = {
    "oversold":    {"rsi_below": 35},
    "overbought":  {"rsi_above": 70},
    "bullish":     {"macd_bullish": True},
    "uptrend":     {"above_ma50": True},
    "52w high":    {"near_52w_high": 3.0},
    "52w low":     {"near_52w_low": 5.0},
    "strong buy":  {"verdict": "STRONG BUY"},
    "strong sell": {"verdict": "STRONG SELL"},
    "buy":         {"verdict": "BUY"},
}


def _detect_intent(question: str) -> dict:
    q = question.lower()

    # Extract known stock names
    symbols = []
    for name, sym in SYMBOL_MAP.items():
        if name in q and sym not in symbols:
            symbols.append(sym)

    # Also catch raw NSE tickers written in caps
    for m in re.findall(r'\b([A-Z]{2,12})(?:\.NS|\.BO)?\b', question):
        sym = m + ".NS"
        if sym not in symbols and len(m) >= 3:
            symbols.append(sym)

    symbols = list(dict.fromkeys(symbols))

    # Score intents
    intent, best = "general", 0
    for name, keywords in INTENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in q)
        if score > best:
            best, intent = score, name

    # 2+ distinct symbols = comparison (unless screener/optimizer)
    if len(symbols) >= 2 and intent not in ("screener", "optimizer"):
        intent = "comparison"

    # Parse screener filters
    screener_filters = {}
    if intent == "screener":
        for kw, flt in SCREENER_KEYWORDS.items():
            if kw in q:
                screener_filters.update(flt)
        m = re.search(r'rsi\s+below\s+(\d+)', q)
        if m:
            screener_filters["rsi_below"] = float(m.group(1))
        m = re.search(r'rsi\s+above\s+(\d+)', q)
        if m:
            screener_filters["rsi_above"] = float(m.group(1))

    log.info(f"Intent={intent} | Symbols={symbols}")
    return {"intent": intent, "symbols": symbols, "screener_filters": screener_filters}


# ── Data gathering ────────────────────────────────────────────────────────────

def _gather_data(intent_data: dict) -> dict:
    intent  = intent_data["intent"]
    symbols = intent_data["symbols"]
    data    = {}

    if intent == "stock_analysis" and symbols:
        data["analyses"] = [_safe(_analysis, s) for s in symbols[:3]]
        data["predictions"] = [
            r for s in symbols[:3]
            if "error" not in (r := _safe(_predict, s))
        ]

    elif intent == "portfolio_review":
        port = _safe(_portfolio)
        data["portfolio"] = port
        if isinstance(port, dict) and port.get("holdings"):
            syms = [h["symbol"] for h in port["holdings"][:5]]
            data["holding_analyses"] = [_safe(_analysis, s) for s in syms]

    elif intent == "comparison" and len(symbols) >= 2:
        data["analyses"] = [_safe(_analysis, s) for s in symbols[:4]]
        data["predictions"] = [
            r for s in symbols[:4]
            if "error" not in (r := _safe(_predict, s))
        ]

    elif intent == "screener":
        data["screener_results"] = _safe(_screener, intent_data.get("screener_filters", {}))

    elif intent == "sector":
        data["sector_data"] = _safe(_sector_heatmap)

    elif intent == "prediction" and symbols:
        data["predictions"] = [_safe(_predict, s) for s in symbols[:3]]
        data["analyses"]    = [_safe(_analysis, s) for s in symbols[:3]]

    elif intent == "optimizer":
        if symbols:
            data["optimization"] = _safe(_optimizer, symbols)
        else:
            port = _safe(_portfolio)
            data["portfolio"] = port
            if isinstance(port, dict) and port.get("holdings"):
                port_syms = [h["symbol"] for h in port["holdings"]]
                if port_syms:
                    data["optimization"] = _safe(_optimizer, port_syms)

    elif intent == "general" and symbols:
        data["analyses"] = [_safe(_analysis, s) for s in symbols[:2]]

    return data


# ── System prompt ─────────────────────────────────────────────────────────────

def _build_system_prompt(gathered: dict) -> str:
    prompt = (
        "You are FinanceGPT, an expert AI financial advisor for Indian equity markets (NSE/BSE). "
        "Give concise, data-driven, actionable insights.\n\n"
        "Rules:\n"
        "• Cite specific numbers (RSI, price, trend, score) from the data provided\n"
        "• Use **bold** for stock names and key figures\n"
        "• Keep it concise: 3–5 short paragraphs max\n"
        "• Never guarantee returns\n"
        "• End with a brief one-line risk disclaimer\n"
        "• If data is missing for something, say so clearly\n"
    )

    if gathered:
        clean = {
            k: v for k, v in gathered.items()
            if not (isinstance(v, dict) and list(v.keys()) == ["error"])
            and v not in (None, [], {})
        }
        if clean:
            data_str = json.dumps(clean, indent=2, default=str)
            if len(data_str) > 4000:
                data_str = data_str[:4000] + "\n... [truncated]"
            prompt += (
                "\n\nREAL-TIME MARKET DATA — base your response on these numbers:\n"
                + data_str + "\n"
            )

    return prompt


# ── Main public API ───────────────────────────────────────────────────────────

def chat(question: str, session_id: str = "default") -> dict:
    """
    Main advisor entry point. Signature is unchanged from original — 
    your FastAPI routes work without any modification.
    """
    if session_id not in _sessions:
        _sessions[session_id] = []
    history = _sessions[session_id]

    intent_data   = _detect_intent(question)
    gathered      = _gather_data(intent_data)
    system_prompt = _build_system_prompt(gathered)
    messages      = history + [{"role": "user", "content": question}]

    try:
        answer = _call_hf(messages=messages, system_prompt=system_prompt, max_tokens=600)

    except EnvironmentError as e:
        answer = str(e)
    except ConnectionError as e:
        answer = str(e)
    except RuntimeError as e:
        answer = (
            f"⚠️ {str(e)}"
        )
    except Exception as e:
        log.exception("Unexpected error")
        answer = f"Unexpected error: {str(e)}"

    history.append({"role": "user",      "content": question})
    history.append({"role": "assistant", "content": answer})
    _sessions[session_id] = history[-20:]

    return {
        "answer":      answer,
        "session_id":  session_id,
        "intent":      intent_data.get("intent", "general"),
        "data_used":   list(gathered.keys()),
        "turn_number": len(_sessions[session_id]) // 2,
    }


def clear_session(session_id: str = "default") -> dict:
    _sessions.pop(session_id, None)
    return {"message": f"Session '{session_id}' cleared"}


def get_history(session_id: str = "default") -> list:
    return _sessions.get(session_id, [])


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print("\n🤖 FinanceGPT — HF Router | type 'quit' to exit, 'clear' to reset\n")
    print("Requires: HF_API_TOKEN=hf_xxx in your .env")
    print("Token permission needed: 'Make calls to Inference Providers'")
    print("Set at: https://huggingface.co/settings/tokens\n")
    print("-" * 55)

    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if q.lower() == "clear":
            clear_session()
            print("✓ Chat cleared.")
            continue

        result = chat(q)
        print(f"\nFinanceGPT: {result['answer']}")
        print(f"\n[intent={result['intent']} | data={result['data_used']} | turn={result['turn_number']}]")