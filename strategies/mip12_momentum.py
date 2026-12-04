# =============================================================================
# mip12_momentum.py  —  MIP-12 MOMENTUM PORTFOLIO  (Nifty 500, long only)
# =============================================================================
# Rank-based momentum portfolio (Definedge "MIP-12" template). Daily candles from
# Yahoo Finance; Nifty 500 members from NSE.
#
#   Universe            Nifty 500 (live list from NSE)
#   Market trend filter NIFTY 500 close > its 20-EMA  — gates NEW buying only
#   Performance period  252 days
#   Retracement         close within 50% of the 52-week high (>= 0.5 x high)
#   Trend filter        close > its 200-EMA
#   Relative momentum   ratio chart (stock / NIFTY 500) above its own 200-EMA
#   Ranking             Volar = 252-day return / annualised 252-day volatility
#   Portfolio           top 20 by Volar, equal weight, rebalanced monthly,
#                       sale proceeds reinvested
#   Exit                a holding is sold when its rank falls below 40 (or when it
#                       stops passing the filters, i.e. drops out of the ranking)
#
# Rebalance: decided on the last trading day of each month from that day's close,
# executed at the NEXT session's open. Position size = equity / 20 (capped by
# cash); whole shares; idle cash earns nothing; no brokerage or tax.
# =============================================================================

import numpy as np
import pandas as pd

from indicators import ema as _ema
from market import index_daily, members, stocks_daily

# ── parameters ───────────────────────────────────────────────────────────────
INDEX          = "NIFTY 500"
MKT_EMA        = 20             # market filter: index above this EMA
PERF_DAYS      = 252            # return / volatility / 52-week-high window
RETRACE_MIN    = 0.50           # close must be >= 50% of the 52-week high
TREND_EMA      = 200
REL_EMA        = 200            # EMA on the stock / index ratio
TOP_N          = 20
EXIT_RANK      = 40
START_EQUITY   = 1_000_000.0
DAILY_DAYS     = 1300
MIN_BARS       = PERF_DAYS + 8


# ── per-stock indicators ──────────────────────────────────────────────────────
def _indicators(df: pd.DataFrame, idx_close: pd.Series):
    """Daily series for one stock on the index calendar -> frame with
    close, open, ret, volar, c_retr, c_trend, c_rel, elig."""
    df = (df.sort_values("date").drop_duplicates("date")
            .merge(idx_close.rename("idx"), left_on="date", right_index=True, how="inner")
            .reset_index(drop=True))
    if len(df) < MIN_BARS:
        return None
    c = df["close"]
    ret = c / c.shift(PERF_DAYS) - 1.0
    vol = c.pct_change().rolling(PERF_DAYS).std() * np.sqrt(252.0)
    out = pd.DataFrame({"date": df["date"], "close": c, "open": df["open"],
                        "ret": ret, "volar": ret / vol.where(vol > 0)})
    hh = df["high"].rolling(PERF_DAYS).max()                      # 52-week high incl. today
    out["c_retr"] = c >= RETRACE_MIN * hh
    out["c_trend"] = c > _ema(c, TREND_EMA)
    ratio = c / df["idx"]
    out["c_rel"] = ratio > _ema(ratio, REL_EMA)
    out["elig"] = out["c_retr"] & out["c_trend"] & out["c_rel"] & out["volar"].notna()
    return out.set_index("date")


# ── build ─────────────────────────────────────────────────────────────────────
def dashboard() -> dict:
    names = members("nifty500")
    idx = index_daily(INDEX, DAILY_DAYS)
    empty = {"stocks": [], "trades": [], "holdings": [], "ranking": [],
             "portfolio": {}, "market": {}, "last_date": None,
             "universe_count": len(names)}
    if idx.empty:
        return empty
    idx_close = idx.set_index("date")["close"]
    idx_ema = _ema(idx["close"], MKT_EMA).to_numpy()
    mkt_ok = (idx["close"].to_numpy() > idx_ema) & ~np.isnan(idx_ema)
    D = pd.DatetimeIndex(idx["date"])
    n = len(D)

    daily = stocks_daily(names, DAILY_DAYS)

    cols, info = [], {}
    C, O, EL, VO = {}, {}, {}, {}
    for isin, sym in names.items():
        df = daily.get(isin)
        ind = None
        if df is not None:
            ind = _indicators(df[["date", "open", "high", "low", "close", "volume"]].copy(), idx_close)
        if ind is None:
            info[isin] = {"symbol": sym, "insufficient": True}
            continue
        cols.append(isin)
        r = ind.reindex(D)
        C[isin], O[isin] = r["close"].to_numpy(float), r["open"].to_numpy(float)
        EL[isin] = r["elig"].eq(True).to_numpy()
        VO[isin] = r["volar"].to_numpy(float)
        last = ind.iloc[-1]
        info[isin] = {"symbol": sym, "insufficient": False,
                      "last_date": str(ind.index[-1])[:10], "last_close": round(float(last["close"]), 2),
                      "ret": round(float(last["ret"]) * 100, 1) if pd.notna(last["ret"]) else None,
                      "volar": round(float(last["volar"]), 2) if pd.notna(last["volar"]) else None,
                      "c_retr": bool(last["c_retr"]), "c_trend": bool(last["c_trend"]),
                      "c_rel": bool(last["c_rel"]), "elig": bool(last["elig"])}

    if not cols:
        return empty
    Cm = np.column_stack([C[k] for k in cols]); Om = np.column_stack([O[k] for k in cols])
    EL = np.column_stack([EL[k] for k in cols]); VO = np.column_stack([VO[k] for k in cols])
    sym_of = [names[k] for k in cols]

    # Keep only real trading days: the index can carry a row on a day the stocks
    # did not trade (or a half-loaded last day). Rebalancing on such a day would
    # see no eligible stock and sell the whole book.
    have = (~np.isnan(Cm)).sum(axis=1)
    keep = have >= 0.5 * np.median(have[have > 0])
    D, Cm, Om, EL, VO = D[keep], Cm[keep], Om[keep], EL[keep], VO[keep]
    mkt_ok, idx_ema = mkt_ok[keep], idx_ema[keep]
    idx_close_v = idx_close[keep]
    n = len(D)

    def plan(i, held):
        """Rebalance decision from the close of bar i -> (sells, buys, rank{j:rank})."""
        ok = EL[i] & ~np.isnan(VO[i])
        js = np.flatnonzero(ok)
        order = js[np.argsort(-VO[i][js], kind="stable")]
        rank = {int(j): r + 1 for r, j in enumerate(order)}
        sells = [j for j in held if j not in rank or rank[j] > EXIT_RANK]
        keep = [j for j in held if j not in sells]
        buys = []
        if mkt_ok[i]:
            buys = [int(j) for j in order[:TOP_N] if int(j) not in keep]
            buys = buys[:max(0, TOP_N - len(keep))]
        return sells, buys, rank

    months = D.to_period("M")
    rebal = {i for i in range(n - 1) if months[i] != months[i + 1]}

    pos, trades, curve = {}, [], []
    cash, pending, started = START_EQUITY, None, False
    px = {}
    for i in range(n):
        if pending is not None:
            sells, buys, rank = pending
            for j in sells:
                o = Om[i, j]
                if np.isnan(o) or j not in pos:
                    continue
                p = pos.pop(j); cash += p["shares"] * o
                trades.append(_row(p, sym_of[j], D[i], o, "RANK" if j in rank else "FILTER",
                                   rank.get(j), i, p["vo_in"]))
            eq = cash + sum(p["shares"] * (Om[i, j] if not np.isnan(Om[i, j]) else px.get(j, p["ep"]))
                            for j, p in pos.items())
            for j in buys:
                o = Om[i, j]
                if np.isnan(o) or o <= 0 or j in pos:
                    continue
                shares = int(min(eq / TOP_N, cash) // o)
                if shares < 1:
                    continue
                cash -= shares * o
                pos[j] = {"shares": shares, "ep": float(o), "e": i, "rank_in": rank[j],
                          "vo_in": float(VO[pending_i, j]), "d": D[i]}
                started = True
            pending = None
        for j in pos:
            if not np.isnan(Cm[i, j]):
                px[j] = float(Cm[i, j])
        if started:
            curve.append((D[i], cash + sum(p["shares"] * px.get(j, p["ep"]) for j, p in pos.items())))
        if i in rebal:
            pending, pending_i = plan(i, list(pos)), i

    # Indicative plan from the latest bar (what a rebalance run now would do).
    sells_now, buys_now, rank_now = plan(n - 1, list(pos))
    holdings = []
    for j, p in pos.items():
        last = px.get(j, p["ep"])
        rk = rank_now.get(j)
        holdings.append({
            "symbol": sym_of[j], "entry_date": str(p["d"])[:10],
            "entry_price": round(p["ep"], 2), "shares": p["shares"],
            "amount": round(p["shares"] * p["ep"]), "last_price": round(last, 2),
            "return_pct": round((last / p["ep"] - 1) * 100, 2),
            "pnl": round(p["shares"] * (last - p["ep"])),
            "rank": rk, "volar": round(float(VO[n - 1, j]), 2) if not np.isnan(VO[n - 1, j]) else None,
            "rank_in": p["rank_in"], "hold_days": n - 1 - p["e"],
            "action": "SELL" if j in sells_now else "HOLD", "status": "OPEN"})
        trades.append(_row(p, sym_of[j], None, last, "OPEN", rk, n - 1, p["vo_in"]))
    holdings.sort(key=lambda h: (h["rank"] is None, h["rank"] or 0))

    held_j = set(pos)
    ranking = []
    for j, r in sorted(rank_now.items(), key=lambda kv: kv[1]):
        if r > EXIT_RANK:
            break
        inf = info[cols[j]]
        ranking.append({"rank": r, "symbol": sym_of[j], "close": inf["last_close"],
                        "ret": inf["ret"], "volar": inf["volar"], "held": j in held_j,
                        "action": ("HOLD" if j in held_j else ("BUY" if j in buys_now else "—"))})

    for k, inf in info.items():
        inf["rank"] = None
    for j, r in rank_now.items():
        info[cols[j]]["rank"] = r
    for j in held_j:
        info[cols[j]]["in_position"] = True
    stocks = sorted(info.values(), key=lambda s: (s.get("insufficient", False),
                                                  s.get("rank") is None, s.get("rank") or 0, s["symbol"]))

    last_date = D[-1]
    market = {"ok": bool(mkt_ok[-1]), "close": round(float(idx_close_v.iloc[-1]), 2),
              "ema": round(float(idx_ema[-1]), 2), "next_rebalance": _next_month_end(last_date)}
    return {"stocks": stocks, "trades": trades, "holdings": holdings, "ranking": ranking,
            "buys_now": [sym_of[j] for j in buys_now], "sells_now": [sym_of[j] for j in sells_now],
            "portfolio": _summary(curve, idx_close_v, len(pos), len(eligible_count(EL[-1], VO[-1]))),
            "market": market, "last_date": str(last_date)[:10],
            "universe_count": len(names)}


def eligible_count(el, vo):
    return np.flatnonzero(el & ~np.isnan(vo))


def _next_month_end(last) -> str:
    """Last weekday of the current month (next month's if that is already past)."""
    d = pd.Timestamp(last)
    for _ in range(2):
        me = d + pd.offsets.BMonthEnd(0)
        if me > d:
            return str(me.date())
        d = d + pd.offsets.MonthBegin(1)
    return str(me.date())


def _row(p, symbol, xdate, xp, status, rank_out, i, vo_in) -> dict:
    ep = p["ep"]
    return {
        "symbol": symbol, "entry_date": str(p["d"])[:10], "entry_price": round(ep, 2),
        "exit_date": str(xdate)[:10] if xdate is not None else None,
        "exit_price": round(float(xp), 2),
        "return_pct": round((float(xp) / ep - 1) * 100, 2),
        "pnl": round(p["shares"] * (float(xp) - ep)),
        "shares": p["shares"], "amount": round(p["shares"] * ep),
        "hold_days": i - p["e"], "rank_in": p["rank_in"], "rank_out": rank_out,
        "volar_in": round(vo_in, 2),
        "status": status,        # OPEN | RANK (fell below 40) | FILTER (left the ranking)
    }


def _summary(curve, idx_close, open_n, eligible_n) -> dict:
    out = {"start": START_EQUITY, "open": open_n, "slots": TOP_N, "eligible": eligible_n,
           "final": START_EQUITY, "total_pct": 0.0, "cagr": None, "max_dd": 0.0,
           "since": None, "bench_pct": None, "bench_cagr": None}
    if len(curve) < 2:
        return out
    eq = np.array([v for _, v in curve])
    d0, d1 = curve[0][0], curve[-1][0]
    years = (d1 - d0).days / 365.25
    peak = np.maximum.accumulate(eq)
    b0, b1 = float(idx_close.loc[:d0].iloc[-1]), float(idx_close.iloc[-1])
    out.update(final=round(float(eq[-1])), since=str(d0)[:10],
               total_pct=round((eq[-1] / START_EQUITY - 1) * 100, 1),
               max_dd=round(float(((eq / peak) - 1).min() * 100), 1),
               bench_pct=round((b1 / b0 - 1) * 100, 1))
    if years >= 1:
        out["cagr"] = round(((eq[-1] / START_EQUITY) ** (1 / years) - 1) * 100, 1)
        out["bench_cagr"] = round(((b1 / b0) ** (1 / years) - 1) * 100, 1)
    return out
