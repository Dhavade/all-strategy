# =============================================================================
# bb_rsi.py  —  BB + RSI(5) REVERSAL  (15-min, Nifty 50 stocks, long only)
# =============================================================================
# 15-minute candles per Nifty 50 stock from Yahoo Finance (last ~8 weeks), then a
# long-only mean-reversion backtest.
#
# INDICATORS (on 15-min CLOSE):
#   • RSI(5)   — Wilder smoothing; centre line 50.
#   • Bollinger Bands(200, 2.0) — mid = SMA(Close,200); band = mid ± 2·STDEV_pop.
#
# ENTRY (Buy) — all true on a candle close, only when flat:
#   1. RSI(5) of this candle  >  50
#   2. RSI(5) of the previous candle  <=  50            (a fresh cross up)
#   3. Close  <  Lower BB(200, 2.0)                     (stretched below)
#   → BUY at the close of that signal candle.
#
# EXIT (Sell) — all true on a later candle close, only when long:
#   1. RSI(5) of this candle  <  50
#   2. RSI(5) of the previous candle  >=  50            (a fresh cross down)
#   3. Close  >  Upper BB(200, 2.0)
#   → SELL 100% at the close of that signal candle.
#
# One position at a time per stock; entry/exit fill at the signal candle's close;
# 0% cost. First BB_PERIOD candles are warm-up.
# =============================================================================
import pandas as pd

from indicators import rsi as _rsi
from market import is_forming, members, stocks_intraday

# ── parameters ───────────────────────────────────────────────────────────────
RSI_PERIOD  = 5
RSI_LEVEL   = 50.0
BB_PERIOD   = 200
BB_MULT     = 2.0
BAR         = "15min"
MIN_CANDLES = BB_PERIOD + RSI_PERIOD + 5     # need the BB warm-up before any signal


def _indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach RSI(5), previous RSI, and Bollinger Band(200, 2.0) columns."""
    df = df.sort_values("date").reset_index(drop=True)
    df["rsi"] = _rsi(df["close"], RSI_PERIOD).values
    df["prev_rsi"] = df["rsi"].shift(1)
    mid = df["close"].rolling(BB_PERIOD).mean()
    std = df["close"].rolling(BB_PERIOD).std(ddof=0)          # population stdev
    df["bb_mid"] = mid
    df["bb_upper"] = mid + BB_MULT * std
    df["bb_lower"] = mid - BB_MULT * std
    up = (df["rsi"] > RSI_LEVEL) & (df["prev_rsi"] <= RSI_LEVEL)
    down = (df["rsi"] < RSI_LEVEL) & (df["prev_rsi"] >= RSI_LEVEL)
    df["buy"] = up & (df["close"] < df["bb_lower"])
    df["sell"] = down & (df["close"] > df["bb_upper"])
    if is_forming(df["date"].iloc[-1], BAR):                  # wait for the candle to close
        df.loc[df.index[-1], ["buy", "sell"]] = False
    return df


def _trade(et, ep, xt, xp, held, status):
    ret = round((xp - ep) / ep * 100, 2) if (ep and xp is not None) else None
    return {
        "entry_date": str(et)[:16] if et is not None else None,
        "entry_price": round(ep, 2) if ep is not None else None,
        "exit_date": str(xt)[:16] if xt is not None else None,
        "exit_price": round(xp, 2) if xp is not None else None,
        "return_pct": ret,
        "held": held,                     # number of 15-min candles held
        "status": status,
    }


def _backtest(df: pd.DataFrame):
    """Long only, one position at a time. Returns list of trades (open last)."""
    n = len(df)
    date = df["date"].tolist(); cl = df["close"].tolist()
    buy = df["buy"].tolist(); sell = df["sell"].tolist()
    trades, entry_i = [], None
    for i in range(n):
        if entry_i is None:
            if buy[i]:
                entry_i = i
        else:
            if sell[i]:
                trades.append(_trade(date[entry_i], float(cl[entry_i]),
                                     date[i], float(cl[i]), i - entry_i, "EXIT"))
                entry_i = None
    if entry_i is not None:                # still holding at the end of the data
        trades.append(_trade(date[entry_i], float(cl[entry_i]),
                             date[n - 1], float(cl[n - 1]), (n - 1) - entry_i, "OPEN"))
    return trades


def _stats(trades: list) -> dict:
    closed = [t for t in trades if t["status"] == "EXIT"]
    rets = [t["return_pct"] for t in closed if t["return_pct"] is not None]
    wins = [r for r in rets if r > 0]
    return {
        "count": len(closed),
        "wins": len(wins),
        "losses": len(closed) - len(wins),
        "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0.0,
        "total_return": round(sum(rets), 2) if rets else 0.0,
        "avg_return": round(sum(rets) / len(rets), 2) if rets else 0.0,
        "best": round(max(rets), 2) if rets else 0.0,
        "worst": round(min(rets), 2) if rets else 0.0,
    }


def dashboard() -> list:
    """Per-stock: latest state, all backtested trades (newest first) and stats."""
    names = members("nifty50")
    data = stocks_intraday(names, "15m")

    out = []
    for isin, sym in names.items():
        df = data.get(isin)
        if df is None or df.empty or len(df) < MIN_CANDLES:
            out.append({"symbol": sym, "isin": isin, "insufficient": True,
                        "candles": 0 if df is None else len(df), "trades": [],
                        "buy_now": False, "in_position": False,
                        "stats": _stats([])})
            continue

        df = _indicators(df.rename_axis("date").reset_index())
        trades = _backtest(df)
        last = df.iloc[-1]
        open_t = [t for t in trades if t["status"] == "OPEN"]

        out.append({
            "symbol": sym, "isin": isin, "insufficient": False,
            "candles": len(df),
            "last_date": str(last["date"])[:16],
            "last_close": round(float(last["close"]), 2),
            "rsi": round(float(last["rsi"]), 2) if pd.notna(last["rsi"]) else None,
            "bb_lower": round(float(last["bb_lower"]), 2) if pd.notna(last["bb_lower"]) else None,
            "bb_upper": round(float(last["bb_upper"]), 2) if pd.notna(last["bb_upper"]) else None,
            "buy_now": bool(df["buy"].iloc[-2 if is_forming(last["date"], BAR) else -1]),
            "in_position": bool(open_t),
            "open_trade": open_t[0] if open_t else None,
            "trades": list(reversed(trades)),
            "stats": _stats(trades),
        })
    return out
