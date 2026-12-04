# =============================================================================
# monthly_rsi.py  —  MONTHLY RSI-70 MOMENTUM  (Nifty 50 or Nifty 500, long only)
# =============================================================================
# Daily candles from Yahoo Finance; index members from NSE. On the Nifty 500 both
# index filters below use the Nifty 500 instead of the Nifty 50.
#
# ENTRY — a long is opened mid-month when ALL of these hold:
#   1. Momentum  : the MONTHLY RSI(14) crosses above 70 (prev month ≤ 70, this
#                  month > 70). The monthly series is sampled MID-MONTH (the
#                  first trading day on/after the 15th), so the cross is read and
#                  acted on mid-month rather than waiting for the month to close.
#   2. Trend     : Nifty 50 close > its daily 200-EMA on the entry day, AND the
#                  stock outperforms the Nifty over the last ~3 months
#                  (RS_DAYS = 63 trading days): stock return > Nifty return.
#   3. Liquidity : entry-day volume > VOL_MULT (1.5) × the 50-day average volume.
#   All three are checked on the mid-month entry day; if any fails, no trade.
#
# EXIT — whichever comes first, from the entry close:
#   +TARGET_PCT (50%) · -STOPLOSS_PCT (15%) · or TIME_EXIT_DAYS (126 ≈ 6 months).
#   Stop is assumed first if both target and stop sit inside one day's range.
# One position at a time per stock.
# =============================================================================
import pandas as pd

from indicators import rsi as _rsi, ema as _ema
from market import finished, index_daily, members, stocks_daily

# ── parameters ───────────────────────────────────────────────────────────────
RSI_PERIOD     = 14
RSI_CROSS      = 70.0     # monthly RSI must cross strictly above this
NIFTY_EMA      = 200      # macro trend filter on the Nifty 50
RS_DAYS        = 63       # relative-strength lookback (~3 months)
VOL_MULT       = 1.5      # entry volume must exceed this × the average
VOL_AVG_DAYS   = 50       # window for the average volume
TARGET_PCT     = 50.0
STOPLOSS_PCT   = 15.0
TIME_EXIT_DAYS = 126      # ~6 months
DAILY_DAYS     = 1300     # ~5 years — enough monthly bars for RSI(14)


def _nifty_frame(index_name: str) -> pd.DataFrame:
    """Index daily close with its 200-EMA (trend filter) and 63-day return
    (relative-strength benchmark)."""
    nf = index_daily(index_name, DAILY_DAYS)
    if nf.empty:
        return nf
    nf["ema200"] = _ema(nf["close"], NIFTY_EMA).values
    nf["ret_rs"] = nf["close"] / nf["close"].shift(RS_DAYS) - 1.0
    return nf.rename(columns={"close": "nifty_close",
                              "ema200": "nifty_ema200",
                              "ret_rs": "nifty_ret"})


def _prep(df: pd.DataFrame, nifty: pd.DataFrame) -> pd.DataFrame:
    """Attach the daily filter inputs to a stock's daily frame."""
    df = df.sort_values("date").reset_index(drop=True)
    df["vol_avg"] = df["volume"].rolling(VOL_AVG_DAYS).mean().shift(1)   # prior 50-day avg
    df["ret_rs"] = df["close"] / df["close"].shift(RS_DAYS) - 1.0
    df = df.merge(nifty[["date", "nifty_close", "nifty_ema200", "nifty_ret"]],
                  on="date", how="left")
    cols = ["nifty_close", "nifty_ema200", "nifty_ret"]
    df[cols] = df[cols].ffill()                 # Yahoo misses the index on a few days
    return df


def _monthly_cross_dates(df: pd.DataFrame) -> list:
    """Dates (mid-month) on which the monthly RSI(14) crosses above RSI_CROSS.

    Each calendar month is represented by its first trading day on/after the
    15th (its close = that month's 'mid-month' value). RSI(14) runs over those.
    """
    tmp = df[["date", "close"]].copy()
    tmp["ym"] = tmp["date"].dt.to_period("M")
    # Per month: first trading day on/after the 15th; a month with none (data
    # ends before the 15th) falls back to its last available day.
    late = tmp[tmp["date"].dt.day >= 15].groupby("ym").head(1)
    rest = tmp.groupby("ym").tail(1)
    rest = rest[~rest["ym"].isin(late["ym"])]
    m = (pd.concat([late, rest]).sort_values("date")
         .reset_index(drop=True)[["date", "close"]])
    if len(m) < RSI_PERIOD + 2:
        return []
    m["rsi"] = _rsi(m["close"], RSI_PERIOD).values
    m["prev"] = m["rsi"].shift(1)
    crossed = m[(m["rsi"] > RSI_CROSS) & (m["prev"] <= RSI_CROSS)]
    return list(crossed["date"])


def _filters_ok(row) -> bool:
    """All three entry filters on one daily row."""
    if pd.isna(row.get("nifty_close")) or pd.isna(row.get("nifty_ema200")):
        return False
    if pd.isna(row.get("ret_rs")) or pd.isna(row.get("nifty_ret")):
        return False
    if pd.isna(row.get("vol_avg")) or not row.get("volume"):
        return False
    trend = row["nifty_close"] > row["nifty_ema200"]           # Nifty > 200-EMA
    rs    = row["ret_rs"] > row["nifty_ret"]                    # stock beats Nifty (3M)
    liq   = row["volume"] > VOL_MULT * row["vol_avg"]           # volume > 1.5× avg
    return bool(trend and rs and liq)


def _trade(sig_date, et, ep, xt, xp, status, held):
    ret = round((xp - ep) / ep * 100, 2) if (ep and xp is not None) else None
    return {
        "signal_date": str(sig_date)[:10] if sig_date is not None else None,
        "entry_date":  str(et)[:10] if et is not None else None,
        "entry_price": round(ep, 2) if ep is not None else None,
        "exit_date":   str(xt)[:10] if xt is not None else None,
        "exit_price":  round(xp, 2) if xp is not None else None,
        "return_pct":  ret,
        "hold_days":   held,
        "status":      status,
    }


def _backtest(df: pd.DataFrame, cross_dates: list):
    """One long at a time: enter on a mid-month cross date whose filters pass;
    exit at +50% / -15% / 126 trading days."""
    n = len(df)
    date = df["date"].tolist()
    hi = df["high"].tolist(); lo = df["low"].tolist(); cl = df["close"].tolist()
    pos_of_date = {d: i for i, d in enumerate(date)}
    trades = []
    busy_until = -1                    # positional index we're held through
    for cd in cross_dates:
        ei = pos_of_date.get(cd)
        if ei is None or ei <= busy_until or ei + 1 >= n or cd.day < 15:
            continue
        if not _filters_ok(df.iloc[ei]):
            continue                    # filters must pass on the entry day
        ep = float(cl[ei])
        tp, sl = ep * (1 + TARGET_PCT / 100.0), ep * (1 - STOPLOSS_PCT / 100.0)
        last = min(ei + TIME_EXIT_DAYS, n - 1)
        exit_i = status = xp = None
        for j in range(ei + 1, last + 1):
            if lo[j] <= sl:
                exit_i, status, xp = j, "STOP", sl; break
            if hi[j] >= tp:
                exit_i, status, xp = j, "TARGET", tp; break
            if j - ei >= TIME_EXIT_DAYS:
                exit_i, status, xp = j, "TIME", float(cl[j]); break
        if exit_i is not None:
            trades.append(_trade(cd, date[ei], ep, date[exit_i], xp, status, exit_i - ei))
            busy_until = exit_i
        else:
            trades.append(_trade(cd, date[ei], ep, None, float(cl[-1]), "OPEN", (n - 1) - ei))
            busy_until = n                 # holding through the end of data
    return trades


UNIVERSES = {"nifty50": "NIFTY 50", "nifty500": "NIFTY 500"}     # members -> benchmark index


def dashboard(universe: str = "nifty50") -> list:
    """Per-stock: live filter state, trades and stats."""
    names = members(universe)
    nifty = _nifty_frame(UNIVERSES[universe])
    daily = stocks_daily(names, DAILY_DAYS)

    out = []
    for isin, sym in names.items():
        df = daily.get(isin)
        if df is None or len(df) < 2 or nifty.empty:
            out.append({"symbol": sym, "insufficient": True, "trades": [],
                        "signal_now": False, "in_position": False,
                        "stats": {"count": 0, "wins": 0, "win_rate": 0.0,
                                  "total_return": 0.0, "avg_return": 0.0}})
            continue

        df = _prep(df, nifty)
        done = finished(df)                     # signals never use today's live candle
        cross_dates = _monthly_cross_dates(done)
        trades = _backtest(df, cross_dates)
        last = done.iloc[-1]
        closed = [t for t in trades if t["status"] in ("TARGET", "STOP", "TIME")]
        wins = [t for t in closed if (t["return_pct"] or 0) > 0]
        rets = [t["return_pct"] for t in closed if t["return_pct"] is not None]
        open_t = [t for t in trades if t["status"] == "OPEN"]
        # A live signal = latest month is a fresh cross AND filters pass today.
        recent_cross = bool(cross_dates) and (done["date"].max() - cross_dates[-1]).days <= 31
        signal_now = recent_cross and _filters_ok(last)

        out.append({
            "symbol": sym, "insufficient": False,
            "last_date":  str(last["date"])[:10],
            "last_close": round(float(df["close"].iloc[-1]), 2),
            "nifty_ok":   bool(pd.notna(last["nifty_ema200"]) and last["nifty_close"] > last["nifty_ema200"]),
            "rs_ok":      bool(pd.notna(last["ret_rs"]) and pd.notna(last["nifty_ret"]) and last["ret_rs"] > last["nifty_ret"]),
            "vol_ok":     bool(pd.notna(last["vol_avg"]) and last["volume"] and last["volume"] > VOL_MULT * last["vol_avg"]),
            "signal_now": signal_now,
            "in_position": bool(open_t),
            "trades": list(reversed(trades)),
            "stats": {
                "count": len(closed),
                "wins": len(wins),
                "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0.0,
                "total_return": round(sum(rets), 2) if rets else 0.0,
                "avg_return": round(sum(rets) / len(rets), 2) if rets else 0.0,
            },
        })
    return out
