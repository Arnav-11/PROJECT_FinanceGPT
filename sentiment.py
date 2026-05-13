"""
sentiment.py
------------
News sentiment analysis for Indian stocks.

Data sources (all FREE, no API key or login required):
  1. yfinance  — Yahoo Finance .news property (primary)
  2. Google News RSS — fallback if yfinance returns nothing

Scoring:
  - Financial keyword matching (bullish / bearish word lists)
  - Recency-weighted overall score

Install dependencies:
    pip install yfinance

Usage:
    from sentiment import get_sentiment
    result = get_sentiment("TCS.NS", "Tata Consultancy Services")
    print(result)
"""

import re
import logging
import urllib.request
import urllib.parse
from datetime import datetime

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Financial keyword lists
# ---------------------------------------------------------------------------

BULLISH_WORDS = {
    "surge", "surges", "surged", "rally", "rallies", "rallied",
    "gain", "gains", "gained", "rise", "rises", "rose", "risen",
    "jump", "jumps", "jumped", "soar", "soars", "soared",
    "profit", "profits", "profitable", "growth", "grew", "grow",
    "strong", "strength", "beat", "beats", "outperform",
    "upgrade", "upgraded", "buy", "record", "high", "boom",
    "positive", "bullish", "upside", "recovery", "recover",
    "dividend", "expansion", "revenue", "win", "wins", "won",
    "deal", "contract", "order", "orders", "acquisition",
    "breakout", "momentum", "opportunity", "robust", "optimistic",
    "exceed", "exceeds", "exceeded", "approve", "approved", "launch",
}

BEARISH_WORDS = {
    "fall", "falls", "fell", "fallen", "drop", "drops", "dropped",
    "decline", "declines", "declined", "slide", "slides", "slid",
    "loss", "losses", "lose", "losing", "lost", "plunge", "plunges",
    "crash", "crashes", "crashed", "slump", "slumps", "slumped",
    "weak", "weakness", "miss", "misses", "missed", "disappoint",
    "downgrade", "downgraded", "sell", "low", "bear", "bearish",
    "debt", "default", "lawsuit", "fine", "penalty", "probe",
    "investigation", "fraud", "negative", "concern", "concerns",
    "risk", "risks", "warning", "warn", "cut", "cuts", "volatile",
    "volatility", "uncertain", "uncertainty", "layoff", "layoffs",
    "recall", "ban", "banned", "reject", "rejected", "delay", "delayed",
}


# ---------------------------------------------------------------------------
# Source 1: yfinance (primary — no API key needed)
# ---------------------------------------------------------------------------

def _fetch_yfinance(symbol: str) -> list[dict]:
    """
    Uses yfinance ticker.news to get recent headlines.
    Returns list of {title, published} dicts.
    """
    try:
        import yfinance as yf  # pip install yfinance
        ticker = yf.Ticker(symbol)
        raw_news = ticker.news  # list of dicts from Yahoo Finance

        if not raw_news:
            return []

        articles = []
        for item in raw_news[:15]:
            # yfinance news item keys: title, link, publisher, providerPublishTime
            title = item.get("title", "").strip()
            if not title:
                continue

            # Convert Unix timestamp to readable string
            ts = item.get("providerPublishTime", 0)
            published = (
                datetime.utcfromtimestamp(ts).strftime("%a, %d %b %Y %H:%M UTC")
                if ts else ""
            )
            articles.append({"title": title, "published": published})

        return articles

    except ImportError:
        log.warning("yfinance not installed. Run: pip install yfinance")
        return []
    except Exception as e:
        log.warning(f"yfinance fetch failed for {symbol}: {e}")
        return []


# ---------------------------------------------------------------------------
# Source 2: Google News RSS (fallback — no API key needed)
# ---------------------------------------------------------------------------

def _fetch_rss(symbol: str, company_name: str = "") -> list[dict]:
    """
    Fetches headlines from Google News RSS.
    Returns list of {title, published} dicts.
    """
    query = company_name if company_name else symbol.replace(".NS", "").replace(".BO", "")
    query = f"{query} stock"
    encoded = urllib.parse.quote(query)
    url = (
        f"https://news.google.com/rss/search"
        f"?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read().decode("utf-8")

        # Try CDATA-wrapped titles first, then plain <title> tags
        titles = re.findall(r"<title><!\[CDATA\[(.*?)\]\]></title>", content)
        if not titles:
            titles = re.findall(r"<title>(.*?)</title>", content)

        pub_dates = re.findall(r"<pubDate>(.*?)</pubDate>", content)

        # Skip feed-level title (first entry)
        titles = titles[1:16]

        articles = []
        for i, title in enumerate(titles):
            pub = pub_dates[i] if i < len(pub_dates) else ""
            articles.append({"title": title.strip(), "published": pub})

        return articles

    except Exception as e:
        log.warning(f"Google News RSS fetch failed for {symbol}: {e}")
        return []


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _score_headline(title: str) -> float:
    """
    Score a headline using keyword matching.
    Returns float in [-1.0, +1.0].
    """
    words = set(re.findall(r"\b\w+\b", title.lower()))
    bull  = len(words & BULLISH_WORDS)
    bear  = len(words & BEARISH_WORDS)
    total = bull + bear
    if total == 0:
        return 0.0
    return round((bull - bear) / total, 3)


def _label(score: float) -> str:
    if score >= 0.3:
        return "POSITIVE"
    elif score <= -0.3:
        return "NEGATIVE"
    return "NEUTRAL"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_sentiment(symbol: str, company_name: str = "") -> dict:
    """
    Fetch news and return sentiment analysis for a stock.

    Parameters
    ----------
    symbol       : NSE/BSE ticker, e.g. "TCS.NS", "RELIANCE.NS", "INFY.NS"
    company_name : Optional — improves Google News RSS search quality

    Returns
    -------
    {
        "symbol":         "TCS.NS",
        "company":        "Tata Consultancy Services",
        "source":         "yfinance" | "google_rss" | "none",
        "overall_score":  0.32,           # -1.0 (very bearish) to +1.0 (very bullish)
        "overall_label":  "POSITIVE",
        "headline_count": 10,
        "breakdown":      {"POSITIVE": 6, "NEUTRAL": 3, "NEGATIVE": 1},
        "headlines": [
            {
                "title":     "TCS wins $500M deal ...",
                "score":     0.5,
                "label":     "POSITIVE",
                "published": "Mon, 06 Apr 2026 08:00 UTC"
            },
            ...
        ]
    }
    """
    # Resolve company name from local stocks list if available
    if not company_name:
        try:
            from stocks_list import INDIAN_STOCKS
            for s in INDIAN_STOCKS:
                if s["symbol"] == symbol:
                    company_name = s["name"]
                    break
        except Exception:
            pass

    # --- Try yfinance first ---
    articles = _fetch_yfinance(symbol)
    source = "yfinance"

    # --- Fallback to Google News RSS ---
    if not articles:
        log.info(f"yfinance returned no news for {symbol}, trying Google RSS...")
        articles = _fetch_rss(symbol, company_name)
        source = "google_rss"

    # --- No data at all ---
    if not articles:
        return {
            "symbol":         symbol,
            "company":        company_name,
            "source":         "none",
            "overall_score":  0.0,
            "overall_label":  "NEUTRAL",
            "headline_count": 0,
            "breakdown":      {"POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0},
            "headlines":      [],
            "error": (
                "Could not fetch news from any source. "
                "Check your internet connection and that yfinance is installed."
            ),
        }

    # --- Score each headline ---
    scored    = []
    breakdown = {"POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0}

    for art in articles:
        score = _score_headline(art["title"])
        lbl   = _label(score)
        breakdown[lbl] += 1
        scored.append({
            "title":     art["title"],
            "score":     score,
            "label":     lbl,
            "published": art["published"],
        })

    # --- Recency-weighted overall score (most recent headline = highest weight) ---
    scores  = [h["score"] for h in scored]
    weights = [1 / (i + 1) for i in range(len(scores))]
    total_w = sum(weights)
    overall = round(sum(s * w for s, w in zip(scores, weights)) / total_w, 3)

    return {
        "symbol":         symbol,
        "company":        company_name,
        "source":         source,
        "overall_score":  overall,
        "overall_label":  _label(overall),
        "headline_count": len(scored),
        "breakdown":      breakdown,
        "headlines":      scored[:10],
    }


# ---------------------------------------------------------------------------
# Quick test  —  run:  python sentiment.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)

    test_stocks = [
        ("TCS.NS",       "Tata Consultancy Services"),
        ("RELIANCE.NS",  "Reliance Industries"),
        ("INFY.NS",      "Infosys"),
    ]

    for sym, name in test_stocks:
        print(f"\n{'='*60}")
        result = get_sentiment(sym, name)
        print(f"  Symbol  : {result['symbol']}  ({result.get('company', '')})")
        print(f"  Source  : {result['source']}")
        print(f"  Score   : {result['overall_score']}  →  {result['overall_label']}")
        print(f"  Headlines fetched: {result['headline_count']}")
        print(f"  Breakdown: {result['breakdown']}")
        print(f"\n  Top headlines:")
        for h in result["headlines"][:5]:
            bar = "▲" if h["label"] == "POSITIVE" else ("▼" if h["label"] == "NEGATIVE" else "─")
            print(f"    {bar} [{h['score']:+.2f}] {h['title'][:80]}")