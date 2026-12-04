# =============================================================================
# rsi_reversal.py  —  4-HOUR RSI(10) OVERSOLD-REVERSAL (indices, LONG only)
# =============================================================================
# 15-minute index candles from Yahoo Finance (last ~8 weeks) joined into 4-Hour
# candles (9:15–12:00 and 12:00–3:30):
#
#   ENTRY (long):  a 4H candle closes with RSI(10) < 30 (oversold)
#                  → buy at the OPEN of the next 4H candle.
#   EXIT (first):  A) a 4H candle closes with RSI(10) > 40 → sell at next open, OR
#                  B) after 10 held 4H bars still not > 40 → sell at the 11th open.
#   STOP-LOSS:     none.
# =============================================================================
import pandas as pd

from indicators import rsi as _rsi
from market import closed_bars, index_intraday, is_forming, resample

RSI_PERIOD  = 10
OVERSOLD    = 30.0
EXIT_LEVEL  = 40.0
MAX_BARS    = 10          # time-stop after 10 held bars → exit on the 11th
BAR         = "4h"        # resample frequency

UNIVERSE = [
    {"index": "NIFTY 50",            "symbol": "NIFTY",      "name": "Nifty 50"},
    {"index": "NIFTY BANK",          "symbol": "BANKNIFTY",  "name": "Bank Nifty"},
    {"index": "NIFTY MIDCAP SELECT", "symbol": "MIDCPNIFTY", "name": "Nifty Midcap Select"},
]


def _bars(index: str) -> pd.DataFrame:
    return resample(index_intraday(index, "15m"), BAR)


def _trade(et, ep, xt, xp, pts, status, sig):
    ret = round(pts / ep * 100, 2) if (pts is not None and ep) else None
    return {
        "signal_time": str(sig) if sig is not None else None,
        "entry_time": str(et) if et is not None else None,
        "entry_price": round(ep, 2) if ep is not None else None,
        "exit_time": str(xt) if xt is not None else None,
        "exit_price": round(xp, 2) if xp is not None else None,
        "points": round(pts, 2) if pts is not None else None,
        "return_pct": ret,
        "status": status,
    }


def _backtest(bars: pd.DataFrame):
    """Walk the 4H bars, one long position at a time, per the entry/exit rules."""
    if bars.empty or len(bars) < RSI_PERIOD + 1:
        return [], bars
    bars = bars.assign(rsi=_rsi(bars["close"], RSI_PERIOD).values)
    n = len(bars)
    idx = bars.index
    trades = []
    k = 0
    while k < n:
        rv = bars["rsi"].iloc[k]
        if pd.isna(rv):
            k += 1
            continue
        if rv < OVERSOLD:                                     # entry signal on bar k
            ei = k + 1
            if ei >= n:                                       # next bar not formed yet
                if is_forming(idx[k], BAR):                   # … nor is this one finished
                    break
                trades.append(_trade(None, None, None, None, None, "PENDING", idx[k]))
                break
            ep = float(bars["open"].iloc[ei])
            exit_i = status = None
            for j in range(ei, n):
                held = j - ei + 1
                if bars["rsi"].iloc[j] > EXIT_LEVEL and (j + 1) < n:
                    exit_i, status = j + 1, "TARGET"; break
                if held >= MAX_BARS and (j + 1) < n:
                    exit_i, status = j + 1, "TIME"; break
            if exit_i is not None:
                xp = float(bars["open"].iloc[exit_i])
                trades.append(_trade(idx[ei], ep, idx[exit_i], xp, xp - ep, status, idx[k]))
                k = exit_i
                continue
            # still open → current = last close
            lc = float(bars["close"].iloc[-1])
            trades.append(_trade(idx[ei], ep, None, lc, lc - ep, "OPEN", idx[k]))
            break
        k += 1
    return trades, bars


def dashboard() -> list:
    """Per-index: 4H bars count, last RSI, trades (newest first) and stats."""
    out = []
    for u in UNIVERSE:
        raw = _bars(u["index"])
        trades, bars = _backtest(raw)
        # Display frame: every 4H candle with its RSI (NaN until 11 bars).
        disp = raw.copy()
        if not disp.empty:
            disp["rsi"] = _rsi(disp["close"], RSI_PERIOD).values
        bar_rows = []
        for ts, r in closed_bars(disp, BAR).tail(60).iterrows():
            rv = r.get("rsi")
            tag = ""
            if pd.notna(rv):
                tag = "OVERSOLD" if rv < OVERSOLD else ("EXIT" if rv > EXIT_LEVEL else "")
            bar_rows.append({
                "time": str(ts)[:16],
                "open": round(float(r["open"]), 2), "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2), "close": round(float(r["close"]), 2),
                "rsi": round(float(rv), 2) if pd.notna(rv) else None, "tag": tag,
            })
        has_rsi = (not disp.empty) and (not pd.isna(disp["rsi"].iloc[-1]))
        closed = [t for t in trades if t["status"] in ("TARGET", "TIME")]
        wins = [t for t in closed if (t["points"] or 0) > 0]
        pts = [t["points"] for t in closed if t["points"] is not None]
        rets = [t["return_pct"] for t in closed if t["return_pct"] is not None]
        out.append({
            "symbol": u["symbol"], "name": u["name"],
            "bars": len(bars),
            "last_price": round(float(bars["close"].iloc[-1]), 2) if not bars.empty else None,
            "last_rsi": round(float(disp["rsi"].iloc[-1]), 2) if has_rsi else None,
            "open_trades": [t for t in trades if t["status"] in ("OPEN", "PENDING")],
            "trades": list(reversed(trades)),
            "bar_rows": list(reversed(bar_rows)),
            "stats": {
                "total": len(closed),
                "wins": len(wins),
                "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0.0,
                "total_points": round(sum(pts), 2) if pts else 0.0,
                "avg_return": round(sum(rets) / len(rets), 2) if rets else 0.0,
            },
        })
    return out
