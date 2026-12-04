# =============================================================================
# etf_breakout.py  —  DAILY ETF BREAKOUT + TREND + MOMENTUM  (long only)
# =============================================================================
# Daily candles from Yahoo Finance, including today's live candle.
#
# THE RULE — all three must be TRUE on the SAME daily close (long only):
#   1. Breakout : Close  >  highest HIGH of the previous LOOKBACK (21) days.
#   2. Trend    : Close  >  the SMA_LEN (50)-day simple moving average.
#   3. Momentum : RSI(RSI_PERIOD=14)  >  RSI_MIN (60).
#
# ENTRY : the NEXT day's open (the candle after the one that fired).
# EXIT  : whichever comes first — +TARGET_PCT (5%) or -STOPLOSS_PCT (5%),
#         measured against the entry price on each later day's High/Low.
#         If both levels sit inside one day's range the STOP is assumed first
#         (conservative — we can't see the intraday path from daily bars).
# One position at a time; scanning resumes the day after an exit.
# =============================================================================
import pandas as pd

from indicators import rsi as _rsi
from market import finished, is_forming, stocks_daily

# ── strategy parameters ──────────────────────────────────────────────────────
LOOKBACK     = 21        # breakout window (highest high of the previous ~1 month)
SMA_LEN      = 50        # medium-term trend filter
RSI_PERIOD   = 14
RSI_MIN      = 60.0      # momentum floor (strictly greater)
TARGET_PCT   = 5.0       # take-profit
STOPLOSS_PCT = 5.0       # stop-loss
DAILY_DAYS   = 400       # enough to warm up the 50-SMA etc.

# The ETF universe, keyed by the ticker you know it as. The name is the sector
# label shown in the UI.
UNIVERSE = [
    {"symbol": "BANKBEES",   "name": "Nifty Bank"},
    {"symbol": "AUTOBEES",   "name": "Nifty Auto"},
    {"symbol": "INFRABEES",  "name": "Nifty Infrastructure"},
    {"symbol": "PHARMABEES", "name": "Nifty Pharma"},
    {"symbol": "ITBEES",     "name": "Nifty IT"},
    {"symbol": "SILVERBEES", "name": "Silver"},
    {"symbol": "GOLDBEES",   "name": "Gold"},
    {"symbol": "METALIETF",  "name": "Nifty Metal"},
    {"symbol": "PVTBANIETF", "name": "Nifty Private Bank"},
    {"symbol": "FMCGIETF",   "name": "Nifty FMCG"},
    {"symbol": "BFSI",       "name": "Nifty Financial Services"},
    {"symbol": "CPSEETF",    "name": "CPSE"},
]

# Traded under a different NSE ticker than the common name.
SYMBOL_ALIASES = {
    "AUTOBEES": "AUTOIETF",
}


def _indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach high21 (previous-21-day high), sma50 and rsi14 to a daily frame."""
    df = df.sort_values("date").reset_index(drop=True)
    # Highest HIGH of the PREVIOUS LOOKBACK days (shift so today is excluded).
    df["high_prev"] = df["high"].shift(1).rolling(LOOKBACK).max()
    df["sma"] = df["close"].rolling(SMA_LEN).mean()
    df["rsi"] = _rsi(df["close"], RSI_PERIOD).values
    return df


def _is_signal(row) -> bool:
    if pd.isna(row["high_prev"]) or pd.isna(row["sma"]) or pd.isna(row["rsi"]):
        return False
    return (row["close"] > row["high_prev"] and
            row["close"] > row["sma"] and
            row["rsi"] > RSI_MIN)


def _trade(sig_date, et, ep, xt, xp, status):
    ret = round((xp - ep) / ep * 100, 2) if (ep and xp is not None) else None
    return {
        "signal_date": str(sig_date)[:10] if sig_date is not None else None,
        "entry_date":  str(et)[:10] if et is not None else None,
        "entry_price": round(ep, 2) if ep is not None else None,
        "exit_date":   str(xt)[:10] if xt is not None else None,
        "exit_price":  round(xp, 2) if xp is not None else None,
        "return_pct":  ret,
        "status":      status,
    }


def _backtest(df: pd.DataFrame):
    """Walk daily bars, one long at a time, per the entry/exit rules."""
    n = len(df)
    if n < SMA_LEN + 1:
        return []
    date = df["date"].tolist()
    op = df["open"].tolist(); hi = df["high"].tolist()
    lo = df["low"].tolist();  cl = df["close"].tolist()
    trades = []
    live = is_forming(date[-1])                       # today's candle can't start a trade
    i = 0
    while i < n - live:
        if not _is_signal(df.iloc[i]):
            i += 1
            continue
        ei = i + 1                                    # enter next day's open
        if ei >= n:                                   # signal on the last bar
            trades.append(_trade(date[i], None, None, None, None, "PENDING"))
            break
        ep = float(op[ei])
        tp = ep * (1 + TARGET_PCT / 100.0)
        sl = ep * (1 - STOPLOSS_PCT / 100.0)
        exit_i = status = xp = None
        for j in range(ei, n):
            if lo[j] <= sl:                           # stop first if both in-range
                exit_i, status, xp = j, "STOP", sl
                break
            if hi[j] >= tp:
                exit_i, status, xp = j, "TARGET", tp
                break
        if exit_i is not None:
            trades.append(_trade(date[i], date[ei], ep, date[exit_i], xp, status))
            i = exit_i + 1
            continue
        # Still open → mark-to-market at the latest close.
        trades.append(_trade(date[i], date[ei], ep, None, float(cl[-1]), "OPEN"))
        break
    return trades


def _bar_rows(df: pd.DataFrame, tail: int = 60) -> list:
    out = []
    for _, r in df.tail(tail).iterrows():
        sig = _is_signal(r)
        out.append({
            "date":  str(r["date"])[:10],
            "close": round(float(r["close"]), 2),
            "high_prev": round(float(r["high_prev"]), 2) if pd.notna(r["high_prev"]) else None,
            "sma":   round(float(r["sma"]), 2) if pd.notna(r["sma"]) else None,
            "rsi":   round(float(r["rsi"]), 2) if pd.notna(r["rsi"]) else None,
            "breakout": bool(pd.notna(r["high_prev"]) and r["close"] > r["high_prev"]),
            "trend":    bool(pd.notna(r["sma"]) and r["close"] > r["sma"]),
            "momentum": bool(pd.notna(r["rsi"]) and r["rsi"] > RSI_MIN),
            "signal": sig,
        })
    return list(reversed(out))


def dashboard() -> list:
    """Per-ETF: latest state, all backtested trades (newest first) and stats."""
    daily = stocks_daily({u["symbol"]: SYMBOL_ALIASES.get(u["symbol"], u["symbol"])
                          for u in UNIVERSE}, DAILY_DAYS)

    out = []
    for u in UNIVERSE:
        sym = u["symbol"]
        df = daily.get(sym)
        if df is None or len(df) < SMA_LEN + 2:
            out.append({
                "symbol": sym, "name": u["name"],
                "days": 0 if df is None else len(df),
                "insufficient": True,
                "trades": [], "bar_rows": [],
                "stats": {"count": 0, "wins": 0, "win_rate": 0.0,
                          "total_return": 0.0, "avg_return": 0.0},
            })
            continue

        df = _indicators(df)
        trades = _backtest(df)
        last = df.iloc[-1]
        closed_day = df.iloc[-2] if is_forming(last["date"]) else last
        closed = [t for t in trades if t["status"] in ("TARGET", "STOP")]
        wins = [t for t in closed if (t["return_pct"] or 0) > 0]
        rets = [t["return_pct"] for t in closed if t["return_pct"] is not None]
        open_t = [t for t in trades if t["status"] in ("OPEN", "PENDING")]

        out.append({
            "symbol": sym, "name": u["name"],
            "days": len(df),
            "insufficient": False,
            "last_date":  str(last["date"])[:10],
            "last_close": round(float(last["close"]), 2),
            "high_prev":  round(float(last["high_prev"]), 2) if pd.notna(last["high_prev"]) else None,
            "sma":        round(float(last["sma"]), 2) if pd.notna(last["sma"]) else None,
            "rsi":        round(float(last["rsi"]), 2) if pd.notna(last["rsi"]) else None,
            "signal_now": _is_signal(closed_day),   # last finished day is a BUY signal
            "in_position": bool(open_t and open_t[0]["status"] == "OPEN"),
            "open_trade": open_t[0] if open_t else None,
            "trades": list(reversed(trades)),
            "bar_rows": _bar_rows(finished(df)),
            "stats": {
                "count": len(closed),
                "wins": len(wins),
                "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0.0,
                "total_return": round(sum(rets), 2) if rets else 0.0,
                "avg_return": round(sum(rets) / len(rets), 2) if rets else 0.0,
            },
        })
    return out
