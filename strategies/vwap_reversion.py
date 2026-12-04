# =============================================================================
# vwap_reversion.py  —  OPTIMIZED VWAP MEAN-REVERSION (40/60 split)  ·  INTRADAY
# =============================================================================
# 30-minute intraday strategy on Nifty 50 and Bank Nifty. Candles from Yahoo
# Finance (last ~8 weeks).
#
# THE RULE (per 30-min candle CLOSE, new entries only up to 15:00):
#   LONG  : close < Session VWAP  AND  close > 14-SMA   -> enter long at close
#   SHORT : close > Session VWAP  AND  close < 14-SMA   -> enter short at close
#
#   Initial stop : entry -/+ 1.5 x ATR(14) at entry.
#   TP1 (40%)    : price touches Session VWAP -> book 40%, trail stop to entry.
#   TP2 (60%)    : price reaches entry -/+ 2.0 x (initial ATR) -> book the rest.
#   EOD          : anything still open at/after 15:15 is squared off. No overnight.
#
# NOTE ON VWAP: an index has no volume feed, so a true volume-weighted VWAP is
# not available here. We use the standard fallback — an ANCHORED SESSION AVERAGE
# of the typical price ((H+L+C)/3), reset at each day's open. The UI says so.
# =============================================================================
from datetime import time

import pandas as pd

from indicators import atr as _atr
from market import closed_bars, index_intraday, is_forming

BAR        = "30min"        # session-aligned: 9:15-9:45, 9:45-10:15, …

SMA_LEN    = 14
ATR_LEN    = 14
SL_ATR     = 1.5            # initial stop = 1.5 x ATR
TP2_ATR    = 2.0           # runner target = 2.0 x initial ATR
TP1_SIZE   = 0.40          # booked when price touches VWAP
TP2_SIZE   = 0.60          # the runner

NO_ENTRY_AFTER = time(15, 0)    # no fresh entries after 3:00 PM
EOD_SQUAREOFF  = time(15, 15)   # force-flat at/after 3:15 PM

UNIVERSE = [
    {"index": "NIFTY 50",   "symbol": "NIFTY",     "name": "Nifty 50"},
    {"index": "NIFTY BANK", "symbol": "BANKNIFTY", "name": "Bank Nifty"},
]


# ── data / indicators ────────────────────────────────────────────────────────
def _bars(index: str) -> pd.DataFrame:
    """30-min OHLC candles (9:15–3:30) with SMA(14), ATR(14) and session VWAP."""
    bars = index_intraday(index, "30m").copy()
    if bars.empty:
        return bars

    bars["sma"] = bars["close"].rolling(SMA_LEN).mean()
    bars["atr"] = _atr(bars["high"], bars["low"], bars["close"], ATR_LEN).values

    # Anchored session VWAP proxy: cumulative mean of typical price per day.
    day = pd.Series(bars.index.normalize(), index=bars.index)
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    bars["vwap"] = (typical.groupby(day).expanding().mean()
                    .reset_index(level=0, drop=True))
    bars["day"] = day
    return bars


# ── backtest ─────────────────────────────────────────────────────────────────
def _new_trade(side, ts, price, atr_val):
    sl = price - SL_ATR * atr_val if side == "LONG" else price + SL_ATR * atr_val
    return {
        "side": side,
        "entry_time": ts,
        "entry_price": float(price),
        "initial_atr": float(atr_val),
        "sl": float(sl),
        "remaining": 1.0,
        "tp1_done": False,
        "exits": [],           # {portion, price, reason, time}
    }


def _book(tr, portion, price, reason, ts):
    tr["exits"].append({"portion": round(portion, 4), "price": float(price),
                        "reason": reason, "time": ts})
    tr["remaining"] = round(tr["remaining"] - portion, 4)


def _finalise(tr, status):
    e = tr["entry_price"]
    sgn = 1.0 if tr["side"] == "LONG" else -1.0
    pts = sum(x["portion"] * sgn * (x["price"] - e) for x in tr["exits"])
    tr["net_points"] = round(pts, 2)
    tr["net_pct"] = round(pts / e * 100, 3) if e else 0.0
    tr["status"] = status
    tr["exit_time"] = str(tr["exits"][-1]["time"])[:16] if tr["exits"] else None
    # human-readable exit summary, e.g. "40% VWAP @ 48210.5 · 60% TP2 @ 48610.0"
    tr["exit_desc"] = " · ".join(
        f"{int(round(x['portion']*100))}% {x['reason']} @ {round(x['price'],2)}"
        for x in tr["exits"])
    return tr


def _manage(tr, bar):
    """Apply SL / TP1 / TP2 to an open trade on this bar. Returns True if closed."""
    h, l = float(bar["high"]), float(bar["low"])
    vwap = float(bar["vwap"])
    ts = bar.name
    e, atr0 = tr["entry_price"], tr["initial_atr"]

    if tr["side"] == "LONG":
        if l <= tr["sl"]:                                   # stop first (conservative)
            _book(tr, tr["remaining"], tr["sl"],
                  "BE" if tr["tp1_done"] else "SL", ts)
            return True
        if not tr["tp1_done"] and h >= vwap:                # TP1 — touch VWAP
            _book(tr, TP1_SIZE, vwap, "VWAP", ts)
            tr["tp1_done"] = True
            tr["sl"] = e                                    # trail to breakeven
        tp2 = e + TP2_ATR * atr0
        if h >= tp2:                                        # TP2 — the runner
            _book(tr, tr["remaining"], tp2, "TP2", ts)
            return True
    else:                                                   # SHORT
        if h >= tr["sl"]:
            _book(tr, tr["remaining"], tr["sl"],
                  "BE" if tr["tp1_done"] else "SL", ts)
            return True
        if not tr["tp1_done"] and l <= vwap:
            _book(tr, TP1_SIZE, vwap, "VWAP", ts)
            tr["tp1_done"] = True
            tr["sl"] = e
        tp2 = e - TP2_ATR * atr0
        if l <= tp2:
            _book(tr, tr["remaining"], tp2, "TP2", ts)
            return True
    return False


def _simulate(bars: pd.DataFrame):
    """Walk 30-min bars day by day. Returns (closed_trades, open_trade_or_None)."""
    if bars.empty:
        return [], None
    closed, open_tr, prev = [], None, None
    live = bars.index[-1] if is_forming(bars.index[-1], BAR) else None

    for ts, bar in bars.iterrows():
        # Day change with a position still open (missing 15:15 bar): square off
        # on the previous bar's close — never carry a position overnight.
        if open_tr is not None and prev is not None and bar["day"] != prev["day"]:
            _book(open_tr, open_tr["remaining"], float(prev["close"]), "EOD", prev.name)
            closed.append(_finalise(open_tr, "CLOSED"))
            open_tr = None

        if open_tr is not None:
            if _manage(open_tr, bar):
                closed.append(_finalise(open_tr, "CLOSED"))
                open_tr = None
            elif ts.time() >= EOD_SQUAREOFF:                # forced EOD square-off
                _book(open_tr, open_tr["remaining"], float(bar["close"]), "EOD", ts)
                closed.append(_finalise(open_tr, "CLOSED"))
                open_tr = None
        elif (ts != live and ts.time() <= NO_ENTRY_AFTER    # enter on finished candles only
              and pd.notna(bar["sma"]) and pd.notna(bar["atr"]) and bar["atr"] > 0):
            c, sma, vwap = float(bar["close"]), float(bar["sma"]), float(bar["vwap"])
            if c < vwap and c > sma:                        # LONG setup
                open_tr = _new_trade("LONG", ts, c, float(bar["atr"]))
            elif c > vwap and c < sma:                      # SHORT setup
                open_tr = _new_trade("SHORT", ts, c, float(bar["atr"]))
        prev = bar

    return closed, open_tr


# ── stats ────────────────────────────────────────────────────────────────────
def _stats(trades: list) -> dict:
    pts = [t["net_points"] for t in trades]
    wins = [p for p in pts if p > 0]
    losses = [p for p in pts if p <= 0]
    gross_profit = sum(wins)
    gross_loss = sum(losses)

    # equity curve (cumulative points) → max drawdown in points
    eq, peak, max_dd = 0.0, 0.0, 0.0
    for p in pts:
        eq += p
        peak = max(peak, eq)
        max_dd = min(max_dd, eq - peak)
    max_dd = abs(max_dd)

    # streaks
    cw = cl = mcw = mcl = 0
    for p in pts:
        if p > 0:
            cw += 1; cl = 0; mcw = max(mcw, cw)
        else:
            cl += 1; cw = 0; mcl = max(mcl, cl)

    total = sum(pts)
    return {
        "count": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(pts) * 100, 2) if pts else 0.0,
        "total_points": round(total, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "profit_factor": round(gross_profit / abs(gross_loss), 2) if gross_loss else None,
        "avg_win": round(gross_profit / len(wins), 2) if wins else 0.0,
        "avg_loss": round(gross_loss / len(losses), 2) if losses else 0.0,
        "expectancy": round(total / len(pts), 2) if pts else 0.0,
        "max_dd": round(max_dd, 2),
        "romd": round(total / max_dd, 2) if max_dd else None,
        "max_consec_wins": mcw,
        "max_consec_losses": mcl,
    }


def _trade_row(t: dict) -> dict:
    e, atr0 = t["entry_price"], t["initial_atr"]
    sl0 = e - SL_ATR * atr0 if t["side"] == "LONG" else e + SL_ATR * atr0
    return {
        "side": t["side"],
        "entry_time": str(t["entry_time"])[:16],
        "entry_price": round(e, 2),
        "initial_atr": round(atr0, 2),
        "sl": round(sl0, 2),
        "exit_time": t.get("exit_time"),
        "exit_desc": t.get("exit_desc") or "—",
        "net_points": t["net_points"],
        "net_pct": t["net_pct"],
        "status": t["status"],
        "result": "WIN" if t["net_points"] > 0 else "LOSS",
    }


def _current_row(t: dict, last_close: float) -> dict:
    e = t["entry_price"]
    sgn = 1.0 if t["side"] == "LONG" else -1.0
    booked = sum(x["portion"] * sgn * (x["price"] - e) for x in t["exits"])
    live = t["remaining"] * sgn * (last_close - e)
    return {
        "side": t["side"],
        "entry_time": str(t["entry_time"])[:16],
        "entry_price": round(e, 2),
        "initial_atr": round(t["initial_atr"], 2),
        "sl": round(t["sl"], 2),
        "remaining_pct": int(round(t["remaining"] * 100)),
        "tp1_done": t["tp1_done"],
        "live_price": round(last_close, 2),
        "unrealized_points": round(booked + live, 2),
        "exit_desc": (" · ".join(
            f"{int(round(x['portion']*100))}% {x['reason']} @ {round(x['price'],2)}"
            for x in t["exits"]) or "—"),
    }


def _bar_rows(bars: pd.DataFrame, tail: int = 60) -> list:
    out = []
    for ts, r in bars.tail(tail).iterrows():
        sma, vwap, c = r.get("sma"), r.get("vwap"), r["close"]
        long_setup = bool(pd.notna(sma) and pd.notna(vwap) and c < vwap and c > sma)
        short_setup = bool(pd.notna(sma) and pd.notna(vwap) and c > vwap and c < sma)
        out.append({
            "time": str(ts)[:16],
            "open": round(float(r["open"]), 2), "high": round(float(r["high"]), 2),
            "low": round(float(r["low"]), 2), "close": round(float(c), 2),
            "vwap": round(float(vwap), 2) if pd.notna(vwap) else None,
            "sma": round(float(sma), 2) if pd.notna(sma) else None,
            "atr": round(float(r["atr"]), 2) if pd.notna(r["atr"]) else None,
            "setup": "LONG" if long_setup else ("SHORT" if short_setup else ""),
        })
    return list(reversed(out))


# ── public entry point ───────────────────────────────────────────────────────
def dashboard() -> list:
    """Per index: current open position (today), closed trades and stats."""
    out = []
    for u in UNIVERSE:
        try:
            bars = _bars(u["index"])
        except Exception as e:                              # never 500 the page
            out.append({"symbol": u["symbol"], "name": u["name"], "error": str(e),
                        "bars": 0, "trades": [], "bar_rows": [],
                        "current": None, "stats": _stats([])})
            continue

        if bars.empty:
            out.append({"symbol": u["symbol"], "name": u["name"], "bars": 0,
                        "trades": [], "bar_rows": [], "current": None,
                        "stats": _stats([])})
            continue

        closed, open_tr = _simulate(bars)
        last_close = float(bars["close"].iloc[-1])
        current = _current_row(open_tr, last_close) if open_tr else None

        out.append({
            "symbol": u["symbol"], "name": u["name"],
            "bars": len(bars),
            "last_time": str(bars.index[-1])[:16],
            "last_close": round(last_close, 2),
            "last_vwap": round(float(bars["vwap"].iloc[-1]), 2) if pd.notna(bars["vwap"].iloc[-1]) else None,
            "last_sma": round(float(bars["sma"].iloc[-1]), 2) if pd.notna(bars["sma"].iloc[-1]) else None,
            "current": current,
            "trades": [_trade_row(t) for t in reversed(closed)],   # newest first
            "bar_rows": _bar_rows(closed_bars(bars, BAR)),
            "stats": _stats(closed),
        })
    return out
