# =============================================================================
# fifteen_day.py  —  15-DAY UPLOADED-PORTFOLIO TRACKER  (5% stop)
# =============================================================================
# Upload an Excel of (symbol, allocation %). Each stock is bought at 2:00 pm on the
# chosen day, then:
#   • STOP — sold at the stop price once a candle closes 5% below entry.
#   • TIME — else sold at 2:00 pm on day 15, counting the buy day as day 1
#            (a 1 July entry sells on 15 July).
# The Nifty 500 is tracked the same way next to each upload, as a yardstick only:
# it never counts in the portfolio's own numbers.
#
# Saved in data/fifteen_day.json. Open positions are recalculated from live prices;
# a finished one is frozen so its result never changes.
# =============================================================================
import io

import pandas as pd

import store
from market import follow, now, price_at, series_from, stocks_daily

STOP_PCT  = 5.0
HOLD_DAYS = 15
CLOCK     = "14:00"
BENCHMARK = "NIFTY 500"
FILE      = "fifteen_day"


# ── the uploaded Excel ───────────────────────────────────────────────────────
def _allocation(v):
    """"4%" or 4 -> 4.0, and an Excel percentage cell (0.04) -> 4.0."""
    text = str(v).replace(",", "").strip()
    try:
        f = float(text.rstrip("% "))
    except ValueError:
        return None
    return round(f * 100 if f <= 1 and "%" not in text else f, 2)


def read_excel(file) -> list:
    """[(symbol, allocation)] — columns are found by name, like in the Django app."""
    df = pd.read_excel(file)

    def col(*words):
        return next((c for c in df.columns if any(w in str(c).lower() for w in words)), None)
    sym = col("symb", "stock", "scrip")
    sym = df.columns[0] if sym is None else sym
    alloc = col("alloc", "weight", "%")
    return [(str(r[sym]).strip().upper(), None if alloc is None else _allocation(r[alloc]))
            for _, r in df.dropna(subset=[sym]).iterrows()]


def sample() -> bytes:
    buf = io.BytesIO()
    pd.DataFrame({"symb": ["SUNPHARMA", "CIPLA", "BAJFINANCE", "HAL", "DLF", "NTPC"],
                  "Revised Allocation %": ["4.0%", "4.0%", "5.0%", "4.0%", "4.0%", "4.0%"]}
                 ).to_excel(buf, index=False)
    return buf.getvalue()


# ── positions ────────────────────────────────────────────────────────────────
def add(items: list, day) -> dict:
    """Start tracking an upload. A stock that is already active is skipped."""
    rows = store.load(FILE, [])
    active = {r["symbol"] for r in rows if not r.get("result")}
    known = stocks_daily({s: s for s, _ in items}, 5)
    batch = now().strftime("%Y%m%d%H%M%S")
    new, dup, unknown = [], [], []
    for sym, alloc in items:
        if sym not in known:
            unknown.append(sym)
        elif sym in active:
            dup.append(sym)
        else:
            active.add(sym)
            new.append({"batch": batch, "symbol": sym, "allocation": alloc, "day": str(day)})
    if new:
        new.append({"batch": batch, "symbol": BENCHMARK, "allocation": None, "day": str(day)})
        store.save(FILE, rows + new)
    return {"added": max(len(new) - 1, 0), "dup": dup, "unknown": unknown}


def clear_active():
    """Remove active positions. Finished ones stay in History."""
    store.save(FILE, [r for r in store.load(FILE, []) if r.get("result")])


def _track(row: dict) -> dict:
    bars = series_from(row["symbol"], row["day"])
    fill = price_at(bars, row["day"], CLOCK)
    if fill is None:
        return {"status": "PENDING"}
    when, price = fill
    until = when.normalize() + pd.Timedelta(days=HOLD_DAYS - 1, hours=14)
    return follow(bars, when, price, until, STOP_PCT, sell_at_stop=True)


def dashboard() -> dict:
    rows = store.load(FILE, [])
    out, changed = [], False
    for r in rows:
        t = r.get("result")
        if not t:
            t = _track(r)
            if t["status"] in ("STOP", "TIME"):
                r["result"], changed = t, True
        out.append({**{k: r[k] for k in ("batch", "symbol", "allocation")},
                    "benchmark": r["symbol"] == BENCHMARK, **t})
    if changed:
        store.save(FILE, rows)
    out.sort(key=lambda r: (r["batch"], not r["benchmark"]), reverse=True)
    return {"active": [r for r in out if r["status"] in ("OPEN", "PENDING")],
            "closed": [r for r in out if r["status"] in ("STOP", "TIME")]}


def summary(rows: list) -> dict:
    """Allocation-weighted return of the portfolio, next to the Nifty 500."""
    mine = [r for r in rows if not r["benchmark"]]
    rets = [r["return_pct"] for r in mine if r.get("return_pct") is not None]
    w = [(r["allocation"], r["return_pct"]) for r in mine
         if r.get("allocation") and r.get("return_pct") is not None]
    total = sum(a for a, _ in w)
    bench = next((r["return_pct"] for r in rows
                  if r["benchmark"] and r.get("return_pct") is not None), None)
    weighted = round(sum(a * x for a, x in w) / total, 2) if total else None
    return {"count": len(mine), "in_profit": sum(x > 0 for x in rets),
            "avg": round(sum(rets) / len(rets), 2) if rets else None,
            "weighted": weighted, "bench": bench,
            "alpha": round(weighted - bench, 2) if None not in (weighted, bench) else None}
