"""
The actual capabilities the assistant has. Each function here is described to
the AI (see ai_engine.TOOL_SCHEMAS) so it can decide when to call it based on
what the user says — there's no command that maps directly to these.

Keep these functions focused and return clean, small data. Let the AI turn
raw data into a natural sentence — don't format prose here.
"""

import time
import yfinance as yf
import feedparser
import pandas as pd
import numpy as np
from pypdf import PdfReader

# Simple in-memory cache: Yahoo Finance rate-limits (HTTP 429) if hit too
# often in a short window, which happens naturally during testing/demoing.
# Caching each symbol's result for a short TTL avoids re-hitting Yahoo for
# the same stock repeatedly, without needing a real cache server for a
# hackathon MVP. Cache resets when the bot restarts — that's fine here.
_cache: dict = {}
_CACHE_TTL_SECONDS = 60


def _cache_get(key: str):
    entry = _cache.get(key)
    if entry and (time.time() - entry["time"]) < _CACHE_TTL_SECONDS:
        return entry["value"]
    return None


def _cache_set(key: str, value):
    _cache[key] = {"value": value, "time": time.time()}


def get_stock_price(symbol: str) -> dict:
    """Fetch current price + basic stats for a ticker.

    symbol: e.g. 'AAPL', 'TSLA', 'RELIANCE.NS' (NSE tickers need the .NS suffix,
            BSE needs .BO — worth explaining this to the user in error cases).
    """
    cache_key = f"price:{symbol.upper()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        if not info or "regularMarketPrice" not in info and "currentPrice" not in info:
            return {"error": f"Couldn't find data for '{symbol}'. Check the ticker symbol."}

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        prev_close = info.get("previousClose")
        change_pct = None
        if price and prev_close:
            change_pct = round(((price - prev_close) / prev_close) * 100, 2)

        result = {
            "symbol": symbol.upper(),
            "price": price,
            "currency": info.get("currency"),
            "change_pct": change_pct,
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
        }
        _cache_set(cache_key, result)
        return result
    except Exception as e:
        return {"error": f"Failed to fetch '{symbol}': {str(e)} — Yahoo Finance may be rate-limiting; try again in a minute."}


def search_news(query: str, max_results: int = 5) -> list[dict]:
    """Search recent news via Google News RSS.

    query: search terms, e.g. 'Nvidia earnings' or 'Nifty market today'
    """
    try:
        url = f"https://news.google.com/rss/search?q={query.replace(' ', '+')}"
        feed = feedparser.parse(url)
        results = []
        for entry in feed.entries[:max_results]:
            results.append({
                "title": entry.get("title"),
                "source": entry.get("source", {}).get("title") if entry.get("source") else None,
                "published": entry.get("published"),
                "link": entry.get("link"),
            })
        return results
    except Exception as e:
        return [{"error": f"News search failed: {str(e)}"}]


def get_company_overview(symbol: str) -> dict:
    """Fetch a short business description + sector/industry — used for context
    the AI can weave into meeting prep (what does this company even do)."""
    try:
        info = yf.Ticker(symbol).info
        return {
            "symbol": symbol.upper(),
            "name": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "summary": (info.get("longBusinessSummary") or "")[:600],
        }
    except Exception as e:
        return {"error": f"Failed to fetch company overview for '{symbol}': {str(e)}"}


def prepare_meeting_brief(symbol: str, company_query: str) -> dict:
    """
    The 'hero' capability: pulls together everything useful before a meeting
    or call with a company, in one shot, instead of the AI having to chain
    three separate tool calls itself.

    symbol: stock ticker if known (e.g. 'RELIANCE.NS'), can be empty string
            if the company isn't public / ticker is unclear
    company_query: the company name as the user said it, used for the news
                   search regardless of whether we have a valid ticker
    """
    brief = {"company_query": company_query}

    if symbol:
        brief["price"] = get_stock_price(symbol)
        brief["overview"] = get_company_overview(symbol)

    brief["recent_news"] = search_news(company_query, max_results=5)
    return brief


def get_technical_analysis(symbol: str, period: str = "3mo") -> dict:
    """
    Computes support/resistance levels and a trend-bias read from historical
    price data. This is a technical INTERPRETATION, not a signal or a
    prediction — the AI should present it that way (see system prompt).

    Support/resistance: recent swing lows/highs over the lookback window —
    a simple, standard approach (not the only valid one, but defensible).

    Trend bias: price position relative to 50-day moving average, plus RSI,
    which are standard technical indicators. This is NOT the same as real
    order-flow / buyer-seller volume data — we don't have access to that
    without a paid Level 2 data feed, so we don't claim to.
    """
    cache_key = f"technicals:{symbol.upper()}:{period}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        df = yf.Ticker(symbol).history(period=period)
        if df.empty:
            return {"error": f"No historical data found for '{symbol}'"}

        closes = df["Close"]
        highs = df["High"]
        lows = df["Low"]
        current_price = round(closes.iloc[-1], 2)

        # Support/resistance from recent swing points (simple rolling window
        # approach — a real product might use pivot points or more advanced
        # peak detection, this is a reasonable MVP version)
        window = 5
        resistance = round(highs.rolling(window).max().dropna().iloc[-10:].max(), 2)
        support = round(lows.rolling(window).min().dropna().iloc[-10:].min(), 2)

        # Trend bias via 50-day MA and RSI
        ma50 = closes.rolling(50).mean().iloc[-1] if len(closes) >= 50 else None
        trend_bias = None
        if ma50 is not None:
            trend_bias = "above_50ma" if current_price > ma50 else "below_50ma"

        delta = closes.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        rsi_series = 100 - (100 / (1 + rs))
        rsi = round(rsi_series.iloc[-1], 1) if not rsi_series.empty and not np.isnan(rsi_series.iloc[-1]) else None

        rsi_read = None
        if rsi is not None:
            if rsi >= 70:
                rsi_read = "overbought"
            elif rsi <= 30:
                rsi_read = "oversold"
            else:
                rsi_read = "neutral"

        result = {
            "symbol": symbol.upper(),
            "current_price": current_price,
            "support": support,
            "resistance": resistance,
            "trend_bias": trend_bias,
            "ma50": round(ma50, 2) if ma50 is not None else None,
            "rsi": rsi,
            "rsi_read": rsi_read,
            "note": "Technical read based on price history, not live order-flow data.",
        }
        _cache_set(cache_key, result)
        return result
    except Exception as e:
        return {"error": f"Failed to compute technical analysis for '{symbol}': {str(e)} — Yahoo Finance may be rate-limiting; try again in a minute."}


def extract_pdf_text(file_path: str, max_chars: int = 15000) -> str:
    """Extract text from a PDF for the AI to summarize/analyze.

    Truncates long documents — for a hackathon MVP this is fine; a production
    version would chunk + embed for documents that don't fit in context.
    """
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
            if len(text) >= max_chars:
                break
        return text[:max_chars]
    except Exception as e:
        return f"[Error reading PDF: {str(e)}]"


def transcribe_voice(file_path: str, groq_client) -> str:
    """Transcribe a voice message using Groq's Whisper endpoint.

    groq_client: an initialized Groq() client, passed in so this stays
                 testable without importing the whole ai_engine module.
    """
    try:
        with open(file_path, "rb") as f:
            transcription = groq_client.audio.transcriptions.create(
                file=(file_path, f.read()),
                model="whisper-large-v3-turbo",
            )
        return transcription.text
    except Exception as e:
        return f"[Error transcribing voice message: {str(e)}]"
