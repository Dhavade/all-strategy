# =============================================================================
# six_month_breakout.py  —  6-MONTH BREAKOUT  (Nifty 50 stocks, long only)
# =============================================================================
# BUY when all six are true on the same daily close:
#   1. Universe ......... in the Nifty 50
#   2. 6-month breakout . Close > highest HIGH of the prior 126 days
#   3. Volume ........... day volume > 2x the prior 20-day average
#   4. Momentum ......... RSI(14) > 60
#   5. Macro trend ...... Nifty 50 close > its 50-day EMA
#   6. Relative strength  stock RSI(14) > Nifty 50 RSI(14)
#
# ENTRY : 10:00 am on the next trading day.
# EXIT  : +10% target, -10% stop, or 25 days — whichever comes first. Target and
#         stop are checked on candle closes.
#
# Trades are rebuilt from price history (last HISTORY_DAYS), one at a time per
# stock, so no trade log has to be stored anywhere.
# =============================================================================
import pandas as pd

from indicators import ema, rsi
from market import finished, follow, index_daily, members, now, price_at, series_from, stocks_daily

LOOKBACK      = 126
VOL_MULT      = 2.0
VOL_DAYS      = 20
RSI_PERIOD    = 14
RSI_MIN       = 60.0
NIFTY_EMA     = 50
TARGET_PCT    = 10.0
STOP_PCT      = 10.0
MAX_HOLD_DAYS = 25
HISTORY_DAYS  = 365
DAILY_DAYS    = 560          # one year of trades + indicator warm-up


def _nifty() -> pd.DataFrame:
    df = finished(index_daily("NIFTY 50", DAILY_DAYS)).set_index("date")
    return pd.DataFrame({"n_close": df["close"], "n_ema": ema(df["close"], NIFTY_EMA),
                         "n_rsi": rsi(df["close"], RSI_PERIOD)})


def _score(df: pd.DataFrame, nifty: pd.DataFrame) -> pd.DataFrame:
    """Every rule on every finished day."""
    df = finished(df).join(nifty, on="date")
    df[list(nifty)] = df[list(nifty)].ffill()
    df["high_126"] = df["high"].rolling(LOOKBACK).max().shift(1)
    df["rsi"] = rsi(df["close"], RSI_PERIOD)
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(VOL_DAYS).mean().shift(1)
    df["breakout"] = df["close"] > df["high_126"]
    df["volume_ok"] = df["vol_ratio"] > VOL_MULT
    df["momentum"] = df["rsi"] > RSI_MIN
    df["macro"] = df["n_close"] > df["n_ema"]
    df["rel_strength"] = df["rsi"] > df["n_rsi"]
    df["signal"] = df[["breakout", "volume_ok", "momentum", "macro", "rel_strength"]].all(axis=1)
    return df


def _trades(symbol: str, signal_days: list) -> list:
    """Replay this stock's signals, one open trade at a time."""
    out, busy_until = [], None
    for day in signal_days:
        if busy_until is not None and day < busy_until:
            continue
        bars = series_from(symbol, day)
        fill = price_at(bars, day + pd.Timedelta(days=1), "10:00")
        if fill is None:
            out.append({"symbol": symbol, "signal_date": day, "status": "PENDING"})
            break
        when, price = fill
        t = follow(bars, when, price, when + pd.Timedelta(days=MAX_HOLD_DAYS),
                   STOP_PCT, TARGET_PCT)
        out.append({"symbol": symbol, "signal_date": day, **t})
        if t["status"] == "OPEN":
            break
        busy_until = t["exit_time"].normalize()
    return out


def dashboard() -> dict:
    names = members("nifty50")
    daily = stocks_daily(names, DAILY_DAYS)
    nifty = _nifty()
    since = now() - pd.Timedelta(days=HISTORY_DAYS)

    stocks, trades = [], []
    for isin, sym in names.items():
        df = daily.get(isin)
        if df is None or len(df) < LOOKBACK + RSI_PERIOD + 2:
            stocks.append({"symbol": sym, "insufficient": True, "signal": False})
            continue
        live = float(df["close"].iloc[-1])
        df = _score(df, nifty)
        last = df.iloc[-1]
        stocks.append({
            "symbol": sym, "insufficient": False, "date": last["date"], "live": live,
            "close": last["close"], "high_126": last["high_126"], "rsi": last["rsi"],
            "vol_ratio": last["vol_ratio"], "breakout": bool(last["breakout"]),
            "volume": bool(last["volume_ok"]), "momentum": bool(last["momentum"]),
            "macro": bool(last["macro"]), "rel_strength": bool(last["rel_strength"]),
            "signal": bool(last["signal"])})
        trades += _trades(sym, list(df.loc[df["signal"] & (df["date"] >= since), "date"]))

    stocks.sort(key=lambda s: (not s["signal"], -(s.get("rsi") or 0)))
    trades.sort(key=lambda t: t["signal_date"], reverse=True)
    n = nifty.iloc[-1]
    return {"stocks": stocks, "trades": trades,
            "nifty": {"close": n["n_close"], "ema": n["n_ema"], "rsi": n["n_rsi"],
                      "bullish": bool(n["n_close"] > n["n_ema"])}}
