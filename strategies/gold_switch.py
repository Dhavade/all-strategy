# =============================================================================
# gold_switch.py  —  21 EMA / 65 SMA INDEX→ETF SWITCH  (config-driven)
# =============================================================================
# Signal on the NIFTY 50 → hold NIFTYBEES or GOLDBEES.
#
# THE RULE (signal on the index close):
#   BUY  : 21 EMA crosses ABOVE 65 SMA  -> hold the EQUITY ETF
#   SELL : 21 EMA crosses BELOW 65 SMA  -> hold the DEFENSIVE ETF
# The portfolio is always fully invested in exactly one of the two ETFs.
#
# EXECUTION : a signal on the close of day T is filled at the NEXT trading day's
#             open (no look-ahead). Each leg pays COST_BPS on entry and exit.
#
# DATA  : daily candles from Yahoo Finance (index and both ETFs).
# =============================================================================
import numpy as np
import pandas as pd

from market import finished, index_daily, stocks_daily

# ── strategy parameters ──────────────────────────────────────────────────────
EMA_SPAN    = 21           # fast — exponential, on the index close
SMA_WINDOW  = 65           # slow — simple, on the index close
COST_BPS    = 5.0          # transaction cost per leg (5 bps = 0.05%)
CAPITAL     = 1_000_000.0  # notional starting capital for the equity curve
DAILY_DAYS  = 900          # ~3.5y of daily bars — enough to warm up the 65-SMA

EQUITY, DEFENSIVE = "NIFTYBEES", "GOLDBEES"     # held on a BUY / on a SELL
INDEX = "NIFTY 50"


# ── data ─────────────────────────────────────────────────────────────────────
def _merged_prices() -> pd.DataFrame:
    """Index close + both ETFs' open/close on the days all three traded."""
    daily = stocks_daily({EQUITY: EQUITY, DEFENSIVE: DEFENSIVE}, DAILY_DAYS)
    df = index_daily(INDEX, DAILY_DAYS).set_index("date")[["close"]]
    df.columns = ["index_close"]
    for sym, prefix in ((EQUITY, "equity"), (DEFENSIVE, "defensive")):
        if sym not in daily:
            return pd.DataFrame()
        d = daily[sym].set_index("date")[["open", "close"]]
        df = df.join(d.rename(columns=lambda c: f"{prefix}_{c}"), how="inner")
    return df


# ── signals ──────────────────────────────────────────────────────────────────
def _add_signals(df: pd.DataFrame, equity: str, defensive: str) -> pd.DataFrame:
    """EMA/SMA, the raw crossover events and the target holding (seeded)."""
    out = df.copy()
    out["ema"] = out["index_close"].ewm(span=EMA_SPAN, adjust=False).mean()
    out["sma"] = out["index_close"].rolling(SMA_WINDOW).mean()
    out["spread"] = out["ema"] - out["sma"]

    valid = out["sma"].notna()
    above = pd.Series(np.nan, index=out.index)
    above[valid] = (out.loc[valid, "ema"] > out.loc[valid, "sma"]).astype(float)

    prev = above.shift(1)
    out["signal"] = ""
    out.loc[(above == 1) & (prev == 0), "signal"] = "BUY"    # crossed above
    out.loc[(above == 0) & (prev == 1), "signal"] = "SELL"   # crossed below
    out["above"] = above
    out["target"] = above.map({1.0: equity, 0.0: defensive})
    return out


# ── backtest ─────────────────────────────────────────────────────────────────
def _backtest(df: pd.DataFrame, equity: str, defensive: str):
    """Simulate the switch (fill at next day's open). Returns (trades, positions, current)."""
    cost = COST_BPS / 10_000.0
    price_col = {equity: "equity_close", defensive: "defensive_close"}
    fill_col = {equity: "equity_open", defensive: "defensive_open"}

    hold = df["target"].shift(1)          # what we must hold at each bar's open
    position, units, equity_val = None, 0.0, CAPITAL
    trades, open_trade, positions = [], None, []

    for dt, row in df.iterrows():
        want = hold.loc[dt]
        if isinstance(want, str) and want != position:
            fill_price = float(row[fill_col[want]])
            if position is not None:                        # close the old leg
                exit_price = float(row[fill_col[position]])
                proceeds = units * exit_price * (1 - cost)
                open_trade.update(
                    exit_date=dt, exit_price=exit_price,
                    return_pct=round(proceeds / open_trade["_entry_value"] - 1, 4) * 100,
                    days_held=(dt - open_trade["entry_date"]).days,
                    status="CLOSED")
                trades.append(open_trade)
                equity_val = proceeds
            units = equity_val * (1 - cost) / fill_price
            open_trade = {
                "asset": want,
                "signal": "BUY" if want == equity else "SELL",
                "entry_date": dt, "entry_price": fill_price,
                "_entry_value": units * fill_price,
            }
            position = want
        if position is not None:
            equity_val = units * float(row[price_col[position]])
        positions.append(position)

    positions = pd.Series(positions, index=df.index)

    # Mark the still-open leg to the latest close so it shows as the live holding.
    current = None
    if open_trade is not None and position is not None:
        last = df.index[-1]
        last_price = float(df.loc[last, price_col[position]])
        value = units * last_price
        current = {
            "asset": position,
            "signal": open_trade["signal"],
            "entry_date": open_trade["entry_date"],
            "entry_price": round(open_trade["entry_price"], 2),
            "live_price": round(last_price, 2),
            "unrealized_pct": round(value / open_trade["_entry_value"] - 1, 4) * 100,
            "days_held": (last - open_trade["entry_date"]).days,
        }
    return trades, positions, current


def _fmt_trade(t: dict) -> dict:
    return {
        "asset": t["asset"],
        "signal": t["signal"],
        "entry_date": str(t["entry_date"])[:10],
        "entry_price": round(t["entry_price"], 2),
        "exit_date": str(t["exit_date"])[:10],
        "exit_price": round(t["exit_price"], 2),
        "return_pct": round(t["return_pct"], 2),
        "days_held": int(t["days_held"]),
        "status": "CLOSED",
    }


def _bar_rows(df: pd.DataFrame, tail: int = 60) -> list:
    out = []
    for dt, r in df.tail(tail).iterrows():
        above = r["above"]
        out.append({
            "date": str(dt)[:10],
            "index_close": round(float(r["index_close"]), 2),
            "ema": round(float(r["ema"]), 2) if pd.notna(r["ema"]) else None,
            "sma": round(float(r["sma"]), 2) if pd.notna(r["sma"]) else None,
            "spread": round(float(r["spread"]), 2) if pd.notna(r["spread"]) else None,
            "above": bool(above == 1) if pd.notna(above) else None,
            "target": r["target"] if isinstance(r["target"], str) else None,
            "signal": r["signal"],
        })
    return list(reversed(out))


def _stats(trades: list, positions: pd.Series, equity: str = "", defensive: str = "") -> dict:
    rets = [t["return_pct"] for t in trades]
    wins = [r for r in rets if r > 0]
    n_bars = len(positions.dropna()) or 1
    return {
        "count": len(trades),
        "wins": len(wins),
        "losses": len(rets) - len(wins),
        "win_rate": round(len(wins) / len(rets) * 100, 1) if rets else 0.0,
        "total_return": round(sum(rets), 2) if rets else 0.0,
        "avg_return": round(sum(rets) / len(rets), 2) if rets else 0.0,
        "best": round(max(rets), 2) if rets else 0.0,
        "worst": round(min(rets), 2) if rets else 0.0,
        "avg_hold": round(sum(t["days_held"] for t in trades) / len(trades), 0) if trades else 0,
        "time_in_equity": round((positions == equity).sum() / n_bars * 100, 1) if equity else 0.0,
        "time_in_defensive": round((positions == defensive).sum() / n_bars * 100, 1) if defensive else 0.0,
    }


# ── public entry point ───────────────────────────────────────────────────────
def dashboard() -> dict:
    """Current holding, past switches, stats and recent signal bars."""
    equity, defensive = EQUITY, DEFENSIVE
    df = _merged_prices()
    if len(df) < SMA_WINDOW + 5:
        return {"ok": False, "error": f"Only {len(df)} trading days of prices available."}

    df = _add_signals(df, equity, defensive)
    trades, positions, current = _backtest(df, equity, defensive)
    last = finished(df.reset_index()).iloc[-1]     # the signal is read on finished days
    period_years = round((df.index[-1] - df.index[0]).days / 365.25, 2)

    return {
        "ok": True,
        "error": None,
        "days": len(df),
        "period_start": str(df.index[0])[:10],
        "period_end": str(df.index[-1])[:10],
        "years": period_years,
        "last_date": str(last["date"])[:10],
        "index_close": round(float(df["index_close"].iloc[-1]), 2),
        "ema": round(float(last["ema"]), 2) if pd.notna(last["ema"]) else None,
        "sma": round(float(last["sma"]), 2) if pd.notna(last["sma"]) else None,
        "spread": round(float(last["spread"]), 2) if pd.notna(last["spread"]) else None,
        "signal_now": last["signal"],
        "target_now": last["target"] if isinstance(last["target"], str) else None,
        "current": current,
        "trades": [_fmt_trade(t) for t in reversed(trades)],   # newest first
        "bars": _bar_rows(finished(df.reset_index()).set_index("date")),
        "stats": _stats(trades, positions, equity, defensive),
    }
