# =============================================================================
# n50_52w_breakout.py  —  NIFTY 50  52-WEEK BREAKOUT  (long)
# =============================================================================
# Universe : the Nifty 50 stocks (live list from NSE).
# Data     : daily candles from Yahoo Finance, including today's live candle.
#
# STEP 1 — signal candle (day T, scanned after the close). A stock qualifies when:
#   1. 52-week breakout : High_T  > max(High over the prior 252 sessions)
#                         Close_T > that same 252-session high
#   2. Stage-2 uptrend  : Close_T > EMA50 > EMA200
#   3. Volume surge     : Volume_T >= 1.5 x SMA20(Volume)   (SMA20 up to and incl. T)
#   4. No RSI cap.
#   The "NIFTY 50 close > EMA200" market filter of the original plan is NOT used.
#
# STEP 2 — buy stop-limit, placed before the open of T+1:
#   trigger = High_T + 0.05 ; limit = High_T x 1.005
#   Open_{T+1} above High_T by <= 2.0% -> filled at the open.
#   Open_{T+1} above High_T by  > 2.0% -> order cancelled (no chasing).
#   Open <= High_T                      -> filled at the trigger if T+1 trades up to it,
#                                          otherwise cancelled at the close.
#
# STEP 3 — portfolio: 10 slots, each = current equity / 10. When more signals fire
#   than there are free slots, the highest Volume / SMA20 ratio is filled first.
#   Unallocated cash sits in a liquid ETF earning ~6% p.a.
#
# STEP 4 — GTT OCO bracket from the entry fill, no trailing:
#   target = entry x 1.30 ; stop = entry x 0.90 ; time exit at the close of day 63.
#   Exits are checked from the day AFTER entry. A gap through a level fills at the
#   open; if stop and target both sit inside one bar, the stop is assumed first.
# =============================================================================
from collections import defaultdict

import numpy as np
import pandas as pd

from indicators import ema as _ema
from market import is_forming, members, stocks_daily

# ── parameters ───────────────────────────────────────────────────────────────
BREAKOUT_DAYS  = 252            # 52-week high lookback (sessions, excl. T)
EMA_MID        = 50
EMA_SLOW       = 200
VOL_DAYS       = 20
VOL_MULT       = 1.5
TRIGGER_ADD    = 0.05           # INR above High_T
LIMIT_MULT     = 1.005          # limit = High_T x 1.005
MAX_GAP_PCT    = 2.0            # cancel the order if the open gaps above High_T by more
TARGET_PCT     = 30.0
STOP_PCT       = 10.0
TIME_EXIT_DAYS = 63
SLOTS          = 10
LIQUID_RATE    = 6.0            # % p.a. on unallocated cash (LIQUIDBEES)
START_EQUITY   = 1_000_000.0
DAILY_DAYS     = 1300           # bars loaded: 252 look-back + EMA200 warm-up + trades
MIN_BARS       = BREAKOUT_DAYS + 1


# ── per-stock indicators and signals ─────────────────────────────────────────
def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = (df.sort_values("date").drop_duplicates("date")
            .reset_index(drop=True))
    c = df["close"]
    df["ema50"] = _ema(c, EMA_MID)
    df["ema200"] = _ema(c, EMA_SLOW)
    df["hh"] = df["high"].rolling(BREAKOUT_DAYS).max().shift(1)   # prior 252 sessions
    df["vsma"] = df["volume"].rolling(VOL_DAYS).mean()
    df["surge"] = df["volume"] / df["vsma"].where(df["vsma"] > 0)
    brk = (df["high"] > df["hh"]) & (c > df["hh"])
    trend = (c > df["ema50"]) & (df["ema50"] > df["ema200"])
    vol = df["surge"] >= VOL_MULT
    df["c_break"], df["c_trend"], df["c_vol"] = brk, trend, vol
    df["signal"] = brk & trend & vol
    return df


def _entry_fill(op_next, hi_next, high_t):
    """Step 2: fill price of the T+1 buy stop-limit, or None if it is cancelled."""
    if op_next > high_t:
        gap = (op_next / high_t - 1.0) * 100.0
        return op_next if gap <= MAX_GAP_PCT else None
    trig = high_t + TRIGGER_ADD
    if hi_next >= trig and trig <= high_t * LIMIT_MULT:
        return trig
    return None


def _exit(op, hi, lo, cl, e, ep):
    """Step 4: GTT bracket from entry bar e -> (exit_idx, price, status).
    exit_idx is None when still open at the end of the data."""
    n = len(cl)
    tp, sl = ep * (1 + TARGET_PCT / 100.0), ep * (1 - STOP_PCT / 100.0)
    for j in range(e + 1, min(e + TIME_EXIT_DAYS, n - 1) + 1):
        if op[j] <= sl:
            return j, op[j], "STOP"
        if op[j] >= tp:
            return j, op[j], "TARGET"
        if lo[j] <= sl:
            return j, sl, "STOP"
        if hi[j] >= tp:
            return j, tp, "TARGET"
        if j - e >= TIME_EXIT_DAYS:
            return j, cl[j], "TIME"
    return None, float(cl[-1]), "OPEN"


# ── build ─────────────────────────────────────────────────────────────────────
def dashboard() -> dict:
    names = members("nifty50")
    daily = stocks_daily(names, DAILY_DAYS)

    stocks, arr = [], {}
    cands = defaultdict(list)              # entry date -> [candidate]
    pend = []                              # signals on the latest bar
    for isin, sym in names.items():
        df = daily.get(isin)
        if df is None or len(df) < MIN_BARS + 1:
            stocks.append({"symbol": sym, "isin": isin, "insufficient": True})
            continue
        df = _prep(df[["date", "open", "high", "low", "close", "volume"]].copy())
        n = len(df)
        a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
        a["date"] = df["date"].tolist()
        a["idx"] = {d: i for i, d in enumerate(a["date"])}
        a["sym"] = sym
        arr[isin] = a

        live = is_forming(a["date"][-1])           # today's candle is not finished yet
        for i in np.flatnonzero(df["signal"].to_numpy()[:n - live]):
            i = int(i)
            if i + 1 < n:
                fp = _entry_fill(a["open"][i + 1], a["high"][i + 1], a["high"][i])
                if fp is None and live and i + 1 == n - 1 and a["open"][i + 1] <= a["high"][i]:
                    pend.append({"isin": isin, "i": i, "surge": float(df["surge"].iat[i])})
                    continue                       # order still waiting for its trigger today
                if fp is not None:
                    cands[a["date"][i + 1]].append(
                        {"isin": isin, "e": i + 1, "sig": i, "ep": float(fp),
                         "surge": float(df["surge"].iat[i])})
            else:
                pend.append({"isin": isin, "i": i, "surge": float(df["surge"].iat[i])})

        last = df.iloc[n - 1 - live]               # rules are read on the last finished day
        stocks.append({
            "symbol": sym, "isin": isin, "insufficient": False,
            "last_date": str(last["date"])[:10],
            "last_close": round(float(a["close"][-1]), 2),
            "hh": round(float(last["hh"]), 2) if pd.notna(last["hh"]) else None,
            "ema50": round(float(last["ema50"]), 2) if pd.notna(last["ema50"]) else None,
            "ema200": round(float(last["ema200"]), 2) if pd.notna(last["ema200"]) else None,
            "surge": round(float(last["surge"]), 2) if pd.notna(last["surge"]) else None,
            "c_break": bool(last["c_break"]), "c_trend": bool(last["c_trend"]),
            "c_vol": bool(last["c_vol"]), "signal": bool(last["signal"]),
        })

    trades, open_pos, curve, missed = _portfolio(arr, cands)
    held = {p["isin"] for p in open_pos}
    last_date = max((a["date"][-1] for a in arr.values()), default=None)
    for s in stocks:
        s["in_position"] = s["isin"] in held

    pending = []
    for p in sorted(pend, key=lambda p: -p["surge"]):
        a = arr[p["isin"]]
        if a["date"][-1] != last_date or p["isin"] in held:
            continue
        h = a["high"][p["i"]]
        pending.append({
            "symbol": a["sym"], "isin": p["isin"], "signal_date": str(a["date"][p["i"]])[:10],
            "high": round(float(h), 2), "close": round(float(a["close"][p["i"]]), 2),
            "trigger": round(float(h) + TRIGGER_ADD, 2),
            "limit": round(float(h) * LIMIT_MULT, 2),
            "cancel_above": round(float(h) * (1 + MAX_GAP_PCT / 100.0), 2),
            "surge": round(p["surge"], 2),
        })
    free = max(0, SLOTS - len(open_pos))
    for k, p in enumerate(pending):
        p["in_slots"] = k < free

    stocks.sort(key=lambda s: (not s.get("signal"), not s.get("in_position"),
                               s.get("insufficient", False), s["symbol"]))
    return {"stocks": stocks, "trades": trades, "pending": pending,
            "portfolio": _summary(trades, open_pos, curve, missed, free),
            "last_date": str(last_date)[:10] if last_date is not None else None,
            "universe_count": len(names)}


# ── portfolio simulation (Step 3) ─────────────────────────────────────────────
def _portfolio(arr, cands):
    """Walk the calendar: fill free slots by volume surge, size = equity / 10,
    park the rest in the liquid ETF. Returns (closed+open trades, open positions,
    equity curve, missed-for-no-slot count)."""
    if not cands:
        return [], [], [], 0
    dates = sorted({d for a in arr.values() for d in a["date"]})
    start = min(cands)
    daily = (1 + LIQUID_RATE / 100.0) ** (1 / 252.0)
    cash = START_EQUITY
    pos, trades, curve, missed = [], [], [], 0
    last_miss = {}

    for d in (x for x in dates if x >= start):
        cash *= daily
        eq_prev = cash + sum(p["shares"] * p["px"] for p in pos)
        held = {p["isin"] for p in pos}
        day = sorted(cands.get(d, []), key=lambda c: -c["surge"])
        for c in day:
            if c["isin"] in held:
                continue
            if len(pos) >= SLOTS:
                # a stock re-signalling on consecutive days is one missed idea
                if c["e"] - last_miss.get(c["isin"], -99) > 5:
                    missed += 1
                last_miss[c["isin"]] = c["e"]
                continue
            size = min(eq_prev / SLOTS, cash)
            shares = int(size // c["ep"])
            if shares < 1:
                continue
            a = arr[c["isin"]]
            xi, xp, status = _exit(a["open"], a["high"], a["low"], a["close"], c["e"], c["ep"])
            cash -= shares * c["ep"]
            p = {"isin": c["isin"], "shares": shares, "px": c["ep"], "ep": c["ep"],
                 "e": c["e"], "sig": c["sig"], "surge": c["surge"], "xi": xi, "xp": xp,
                 "status": status, "xdate": a["date"][xi] if xi is not None else None}
            pos.append(p); held.add(c["isin"])
        keep = []
        for p in pos:
            a = arr[p["isin"]]
            i = a["idx"].get(d)
            if i is not None:
                p["px"] = float(a["close"][i])
            if p["xdate"] is not None and p["xdate"] == d:
                cash += p["shares"] * p["xp"]
                trades.append(_trade_row(arr, p))
            else:
                keep.append(p)
        pos = keep
        curve.append((d, cash + sum(p["shares"] * p["px"] for p in pos)))

    for p in pos:                                  # still open at the end of the data
        trades.append(_trade_row(arr, p))
    return trades, pos, curve, missed


def _trade_row(arr, p) -> dict:
    a = arr[p["isin"]]
    ep, xp, n = p["ep"], p["xp"], len(a["close"])
    h = a["high"][p["sig"]]
    return {
        "symbol": a["sym"],
        "signal_date": str(a["date"][p["sig"]])[:10],
        "entry_date": str(a["date"][p["e"]])[:10],
        "entry_price": round(ep, 2),
        "stop": round(ep * (1 - STOP_PCT / 100.0), 2),
        "target": round(ep * (1 + TARGET_PCT / 100.0), 2),
        "shares": p["shares"], "amount": round(p["shares"] * ep),
        "surge": round(p["surge"], 2),
        "exit_date": str(a["date"][p["xi"]])[:10] if p["xi"] is not None else None,
        "exit_price": round(xp, 2),
        "return_pct": round((xp - ep) / ep * 100, 2),
        "pnl": round(p["shares"] * (xp - ep)),
        "hold_days": (p["xi"] if p["xi"] is not None else n - 1) - p["e"],
        "status": p["status"],
        "high_t": round(float(h), 2),
    }


def _summary(trades, open_pos, curve, missed, free) -> dict:
    out = {"start": START_EQUITY, "slots": SLOTS, "open": len(open_pos),
           "free_slots": free, "missed": missed,
           "final": START_EQUITY, "total_pct": 0.0, "cagr": None, "max_dd": 0.0,
           "since": None}
    if len(curve) < 2:
        return out
    eq = np.array([v for _, v in curve])
    years = (curve[-1][0] - curve[0][0]).days / 365.25
    peak = np.maximum.accumulate(eq)
    out.update(final=round(float(eq[-1])),
               total_pct=round((eq[-1] / START_EQUITY - 1) * 100, 1),
               max_dd=round(float(((eq / peak) - 1).min() * 100), 1),
               since=str(curve[0][0])[:10],
               cagr=round(((eq[-1] / START_EQUITY) ** (1 / years) - 1) * 100, 1)
               if years >= 1 else None)
    return out
