# =============================================================================
# ema_breakout.py  —  30-MINUTE EMA(13) CONTINUATION BREAKOUT (Nifty 50, Bank Nifty)
# =============================================================================
# 30-minute candles from Yahoo Finance (last ~8 weeks), EMA(EMA_LEN) on closes, and
# the continuation trigger — the ONLY conditions that produce a BUY or a SELL:
#
#   LONG (Buy) continuation:
#     Setup   : a completed 30-min candle floats ENTIRELY ABOVE the 13 EMA —
#               its LOW is strictly greater than the EMA.
#     Trigger : the IMMEDIATE next candle CLOSES above that candle's HIGH → BUY,
#               entered at that next candle's CLOSE (a real price above the level).
#   SHORT (Sell) continuation:
#     Setup   : a completed 30-min candle floats ENTIRELY BELOW the 13 EMA —
#               its HIGH is strictly less than the EMA.
#     Trigger : the IMMEDIATE next candle CLOSES below that candle's LOW → SELL,
#               entered at that next candle's CLOSE.
#
# Always-in-market: it flips between BUY and SELL. P&L is realised on each flip.
# EMA_LEN is the single source of truth for the period — the UI labels read it.
# =============================================================================
import pandas as pd

from indicators import ema as _ema
from market import closed_bars, index_intraday, is_forming

EMA_LEN = 13
BAR     = "30min"

UNIVERSE = [
    {"index": "NIFTY 50",   "symbol": "NIFTY",     "name": "Nifty 50"},
    {"index": "NIFTY BANK", "symbol": "BANKNIFTY", "name": "Bank Nifty"},
]


def _bars(index: str) -> pd.DataFrame:
    """30-minute OHLC candles (9:15–3:30) with the EMA."""
    bars = index_intraday(index, "30m").copy()
    if not bars.empty:
        bars["ema"] = _ema(bars["close"], EMA_LEN).values
    return bars


def _run(bars: pd.DataFrame):
    """Walk the 30-min candles → list of flips (BUY/SELL) + current position."""
    flips = []
    if bars.empty or "ema" not in bars:
        return flips, None
    pos = None
    last_buy = last_sell = None
    n = len(bars) - is_forming(bars.index[-1], BAR)      # the trigger candle must be closed
    idx = bars.index
    for i in range(n - 1):                      # need candle i+1 to enter
        t = bars.iloc[i]
        ema = t["ema"]
        if pd.isna(ema):
            continue
        nxt = bars.iloc[i + 1]
        o, h, l, c = float(nxt["open"]), float(nxt["high"]), float(nxt["low"]), float(nxt["close"])

        # LONG continuation: setup candle floats ENTIRELY ABOVE the EMA
        # (low strictly > EMA); the IMMEDIATE next candle must CLOSE above the
        # setup candle's HIGH. Entry is that next candle's CLOSE — a real traded
        # price above the level, so entry != trigger.
        if pos != "BUY" and t["low"] > ema:                     # BUY setup
            trig = float(t["high"])
            if c > trig:                                        # next candle CLOSES above the high
                bp = c
                pct = round((last_sell - bp) / bp * 100, 2) if (pos == "SELL" and last_sell) else None
                f = _flip("BUY", pos, idx[i], idx[i + 1], bp, trig, pct)
                f["setup"], f["entry"] = _ohlc(t), _ohlc(nxt)
                flips.append(f)
                last_buy, pos = bp, "BUY"

        # SHORT continuation: setup candle floats ENTIRELY BELOW the EMA
        # (high strictly < EMA); the IMMEDIATE next candle must CLOSE below the
        # setup candle's LOW. Entry is that next candle's CLOSE.
        elif pos != "SELL" and t["high"] < ema:                 # SELL setup
            trig = float(t["low"])
            if c < trig:                                        # next candle CLOSES below the low
                sp = c
                pct = round((sp - last_buy) / last_buy * 100, 2) if (pos == "BUY" and last_buy) else None
                f = _flip("SELL", pos, idx[i], idx[i + 1], sp, trig, pct)
                f["setup"], f["entry"] = _ohlc(t), _ohlc(nxt)
                flips.append(f)
                last_sell, pos = sp, "SELL"
    return flips, pos


def _ohlc(row) -> dict:
    """Open/High/Low/Close (+ EMA when present) for a 30-min candle Series."""
    return {
        "open": round(float(row["open"]), 2),
        "high": round(float(row["high"]), 2),
        "low": round(float(row["low"]), 2),
        "close": round(float(row["close"]), 2),
        "ema": round(float(row["ema"]), 2) if "ema" in row and pd.notna(row["ema"]) else None,
    }


def _flip(side, prev, trig_ts, entry_ts, price, trig, pct):
    return {
        "side": side,
        "from": prev or "—",
        "trigger_time": str(trig_ts)[:16],
        "trigger": round(trig, 2),
        "entry_time": str(entry_ts)[:16],
        "entry_price": round(price, 2),
        "realized_pct": pct,
        "status": ("FRESH_" + side) if prev in ("BUY", "SELL") else side,
    }


def dashboard() -> list:
    out = []
    for u in UNIVERSE:
        bars = _bars(u["index"])
        flips, pos = _run(bars)
        realized = [f["realized_pct"] for f in flips if f["realized_pct"] is not None]
        wins = sum(1 for r in realized if r > 0)
        has_ema = (not bars.empty) and (not pd.isna(bars["ema"].iloc[-1]))
        bar_rows = []
        for ts, r in closed_bars(bars, BAR).tail(60).iterrows():
            e = r.get("ema")
            side = ""
            if pd.notna(e):
                side = "ABOVE" if r["low"] > e else ("BELOW" if r["high"] < e else "")
            bar_rows.append({
                "time": str(ts)[:16],
                "open": round(float(r["open"]), 2), "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2), "close": round(float(r["close"]), 2),
                "ema": round(float(e), 2) if pd.notna(e) else None, "side": side,
            })
        out.append({
            "symbol": u["symbol"], "name": u["name"],
            "bars": len(bars),
            "position": pos or "—",
            "last_price": round(float(bars["close"].iloc[-1]), 2) if not bars.empty else None,
            "last_ema": round(float(bars["ema"].iloc[-1]), 2) if has_ema else None,
            "flips": list(reversed(flips)),
            "current": flips[-1] if flips else None,
            "bar_rows": list(reversed(bar_rows)),
            "stats": {
                "flips": len(flips),
                "closed": len(realized),
                "wins": wins,
                "win_rate": round(wins / len(realized) * 100, 1) if realized else 0.0,
                "total_pct": round(sum(realized), 2) if realized else 0.0,
            },
        })
    return out
