# =============================================================================
# market.py  —  LIVE MARKET DATA  (no database)
# =============================================================================
#   Prices (stocks, ETFs, indices) ... Yahoo Finance chart API
#   Nifty 50 / Nifty 500 members ..... NSE official index lists (CSV)
#
# Every time in this app is Indian time, stored without a timezone.
#
# THE LIVE CANDLE: during the session the last candle is still forming. The
# strategies use it for fills, exits and live P&L, but never to create a NEW
# signal, because an unfinished candle can still change. is_forming() tells them.
# =============================================================================
import io
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

STORE = Path(__file__).with_name("data")        # saved index lists + your own entries
STORE.mkdir(exist_ok=True)

YAHOO_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
NSE_HOSTS = ("https://nsearchives.nseindia.com/content/indices",
             "https://www.niftyindices.com/IndexConstituent")
HEADERS = {"User-Agent": "Mozilla/5.0"}

INDEX = {                                       # name used in this app -> Yahoo symbol
    "NIFTY 50":       "^NSEI",
    "NIFTY BANK":     "^NSEBANK",
    "NIFTY 500":      "^CRSLDX",
    "NIFTY MIDCAP SELECT": "NIFTY_MID_SELECT.NS",
}

DAILY_DAYS = 1980                               # calendar days ≈ 1300+ trading days
INTRADAY_RANGE = {"15m": "60d", "30m": "60d", "60m": "730d"}     # Yahoo's limits, in sessions
FINE_DAYS = 80                                  # calendar days safely covered by 15m candles
SESSION_OPEN, SESSION_CLOSE = "09:15", "15:30"
DAY_FINAL = pd.Timedelta(hours=15, minutes=45)  # today's daily candle is final after this

WORKERS = 8
_CACHE, _LOCK = {}, threading.Lock()            # (symbol, interval) -> (time, DataFrame)
_local = threading.local()


class DataError(RuntimeError):
    """Live data could not be loaded."""


def now() -> pd.Timestamp:
    """Current Indian time."""
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


def clear_cache():
    with _LOCK:
        _CACHE.clear()


# ── Yahoo Finance ────────────────────────────────────────────────────────────
def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(HEADERS)
    return _local.s


def _download(symbol: str, interval: str) -> pd.DataFrame:
    """One symbol's candles from Yahoo. Empty frame = Yahoo has no such symbol."""
    if interval == "1d":
        end = int(_time.time())
        params = {"period1": end - DAILY_DAYS * 86400, "period2": end + 86400, "interval": "1d"}
    else:
        params = {"range": INTRADAY_RANGE[interval], "interval": interval}
    error = None
    for attempt in range(4):
        url = f"{YAHOO_HOSTS[attempt % 2]}/v8/finance/chart/{quote(symbol)}"
        try:
            r = _session().get(url, params=params, timeout=25)
            if r.status_code == 404:
                return pd.DataFrame()
            if r.status_code == 200:
                return _parse(r.json()["chart"]["result"][0], interval)
            error = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            error = type(e).__name__
        _time.sleep(0.7 * 2 ** attempt)
    raise DataError(f"Yahoo Finance did not return {symbol} ({error})")


def _parse(res: dict, interval: str) -> pd.DataFrame:
    stamps = res.get("timestamp")
    if not stamps:
        return pd.DataFrame()
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                      dtype=float).round(2)
    df.index = (pd.to_datetime(stamps, unit="s", utc=True)
                .tz_convert("Asia/Kolkata").tz_localize(None))
    df = df.sort_index()
    if interval == "1d":
        df.index = df.index.normalize()
        df = df[~df.index.duplicated(keep="last")]
    blank = df.index[df[["open", "high", "low", "close"]].isna().any(axis=1) | (df["close"] <= 0)]
    df = df.drop(blank)
    if interval == "1d":
        df.attrs["blank"] = [d for d in blank if d > now() - pd.Timedelta(days=FINE_DAYS)]
        return df
    # Yahoo adds one extra row stamped with the last trade time; resampling folds
    # it into the candle it belongs to. Candles start at 9:15.
    df = df.between_time(SESSION_OPEN, SESSION_CLOSE, inclusive="left")
    return resample(df, interval.replace("m", "min"), "15min")


def resample(df: pd.DataFrame, bar: str, offset: str = "0min") -> pd.DataFrame:
    if df.empty:
        return df
    return (df.resample(bar, offset=offset)
              .agg({"open": "first", "high": "max", "low": "min", "close": "last",
                    "volume": "sum"})
              .dropna(subset=["close"]))


def _get(symbol: str, interval: str, ttl: float) -> pd.DataFrame:
    key = (symbol, interval)
    with _LOCK:
        hit = _CACHE.get(key)
    if hit and _time.time() - hit[0] < ttl:
        return hit[1]
    df = _download(symbol, interval)
    if df.empty and symbol.endswith(".NS") and interval == "1d":
        df = _download(symbol[:-3] + ".BO", interval)       # not on NSE -> BSE price
    if df.attrs.get("blank"):
        df = _fill_blank_days(df, symbol)
    with _LOCK:
        _CACHE[key] = (_time.time(), df)
    return df


def _fill_blank_days(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Yahoo sometimes returns an empty daily row (often yesterday's, for ETFs) although
    the stock traded. Rebuild those days from the 15-min candles."""
    bars = _get(symbol, "15m", 60)
    if bars.empty:
        return df
    days = resample(bars, "1D")
    return pd.concat([df, days[days.index.isin(df.attrs["blank"])]]).sort_index()


def _get_many(symbols: list, interval: str) -> dict:
    """{symbol: candles}. A symbol that fails is left out; if every one fails the
    error is raised, so a dead connection never looks like 'no signals'."""
    ttl = 900 if len(symbols) > 100 else 60                 # big lists refresh slower
    errors = []

    def one(s):
        try:
            return s, _get(s, interval, ttl)
        except DataError as e:
            errors.append(str(e))
            return s, pd.DataFrame()

    with ThreadPoolExecutor(WORKERS) as ex:
        out = {s: d for s, d in ex.map(one, symbols) if not d.empty}
    if not out and errors:
        raise DataError(errors[0])
    return out


# ── split repair ─────────────────────────────────────────────────────────────
SPLIT_RATIOS = (2, 3, 4, 5, 10)     # N-for-1 splits / bonuses we recognise


def _snap(rv):
    """One-day close ratio -> the split factor it matches (1/N for a drop, N for a
    jump), within 15% (the split day can also move), else None."""
    best, err = None, 0.15
    for k in SPLIT_RATIOS:
        for f in (1.0 / k, float(k)):
            e = abs(rv / f - 1.0)
            if e <= err:
                best, err = f, e
    return best


def _adjust_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the price level of one stock's daily bars.

    Yahoo leaves a few old splits unadjusted (a 4-for-1 shows as a one-day -75%),
    which would fake a crash in every return, stop and RSI test. Level shifts matching
    N-for-1 (N = 2,3,4,5,10) are found; a jump that is reversed by the opposite
    shift within 60 bars is a bad segment and is rescaled to its neighbours; a drop
    with no reversal is a real split and everything before it is scaled down."""
    c = df["close"].to_numpy(float)
    n = len(c)
    if n < 2:
        return df
    r = c[1:] / c[:-1]
    ev = []                                           # (first bar at the new level, factor)
    for i in np.flatnonzero((r < 0.6) | (r > 1.7)):
        f = _snap(r[i])
        if f is not None:
            ev.append((int(i) + 1, f))
    if not ev:
        return df
    fac = np.ones(n)
    stack = []
    for e, f in ev:
        if stack and abs(stack[-1][1] * f - 1.0) < 1e-9 and e - stack[-1][0] <= 60:
            e0, _ = stack.pop()
            fac[e0:e] *= f                            # bring the odd segment back
        else:
            stack.append((e, f))
    for e, f in stack:
        if f < 1.0:                                   # unreversed drop = real split
            fac[:e] *= f
    if (fac == 1.0).all():
        return df
    df = df.copy()
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].to_numpy(float) * fac
    return df


# ── what the strategies call ─────────────────────────────────────────────────
def _as_daily(df: pd.DataFrame, days: int) -> pd.DataFrame:
    return df.tail(days).rename_axis("date").reset_index()


def stocks_daily(names: dict, days: int) -> dict:
    """{isin: NSE symbol} -> {isin: daily candles [date, open, high, low, close, volume]}."""
    got = _get_many([f"{s}.NS" for s in names.values()], "1d")
    return {i: _adjust_splits(_as_daily(got[f"{s}.NS"], days))
            for i, s in names.items() if f"{s}.NS" in got}


def index_daily(name: str, days: int) -> pd.DataFrame:
    return _as_daily(_get(INDEX[name], "1d", 60), days)


def stocks_intraday(names: dict, interval: str) -> dict:
    got = _get_many([f"{s}.NS" for s in names.values()], interval)
    return {i: got[f"{s}.NS"] for i, s in names.items() if f"{s}.NS" in got}


def index_intraday(name: str, interval: str) -> pd.DataFrame:
    return _get(INDEX[name], interval, 60)


def series_from(symbol: str, start) -> pd.DataFrame:
    """Finest intraday candles that reach back to `start`: 15-min for the last ~8
    weeks, hourly before that. `symbol` is an NSE symbol or an INDEX name."""
    sym = INDEX.get(symbol, f"{symbol}.NS")
    fine = pd.Timestamp(start) > now().normalize() - pd.Timedelta(days=FINE_DAYS)
    return _get(sym, "15m" if fine else "60m", 60)


def price_at(bars: pd.DataFrame, day, clock: str):
    """Price at `clock` (e.g. "14:00") on `day` -> (time, price), or None if that has
    not traded yet. Weekends and holidays roll forward to the next trading day."""
    later = bars[bars.index >= pd.Timestamp(day).normalize()].between_time(clock, SESSION_CLOSE)
    return None if later.empty else (later.index[0], float(later["open"].iloc[0]))


def follow(bars: pd.DataFrame, entry_time, entry: float, until, stop_pct: float,
           target_pct: float = None, sell_at_stop: bool = False) -> dict:
    """Track one long trade: stop, target (optional), else sell at `until`.
    As in the Django app, levels are checked on candle CLOSES only, and the trade is
    sold at that close (`sell_at_stop`: at the stop price itself)."""
    until = pd.Timestamp(until)
    bar = bars.index.to_series().diff().min()               # 15 minutes or 1 hour
    held = bars.loc[(bars.index >= entry_time) & (bars.index < until), "close"]
    ends = [min(t + bar, t.normalize() + pd.Timedelta(hours=15, minutes=30)) for t in held.index]
    level = entry * (1 - stop_pct / 100)
    sl = round(level, 2)
    level = level if sell_at_stop else sl                   # Django rounds it only for 6-Month
    tp = round(entry * (1 + target_pct / 100), 2) if target_pct else float("inf")
    out = {"entry_time": entry_time, "entry_price": round(entry, 2), "stop": sl,
           "target": tp if target_pct else None, "status": "OPEN", "exit_time": None,
           "last_price": round(entry, 2)}
    hi = lo = entry
    for end, close in zip(ends, held):
        out["last_price"] = close
        hi, lo = max(hi, close), min(lo, close)
        if end > now():                                     # still forming: live price only
            continue
        if close >= tp:
            out.update(status="TARGET", exit_time=end)
            break
        if close <= level:
            out.update(status="STOP", exit_time=end, last_price=sl if sell_at_stop else close)
            break
    else:
        if now() >= until:
            traded = ends and ends[-1].normalize() == until.normalize()
            out.update(status="TIME", exit_time=until if traded or not ends else ends[-1])
    out["max_up"], out["max_down"] = (round((x / entry - 1) * 100, 2) for x in (hi, lo))
    out["return_pct"] = round((out["last_price"] / entry - 1) * 100, 2)
    return out


def finished(df: pd.DataFrame) -> pd.DataFrame:
    """Daily candles without today's unfinished one."""
    return df.iloc[:-1] if len(df) and is_forming(df["date"].iloc[-1]) else df


def closed_bars(bars: pd.DataFrame, bar: str) -> pd.DataFrame:
    """Intraday candles without the unfinished one."""
    return bars.iloc[:-1] if len(bars) and is_forming(bars.index[-1], bar) else bars


def is_forming(last, bar: str = "1d") -> bool:
    """True while the candle that starts at `last` has not finished."""
    last = pd.Timestamp(last)
    if bar == "1d":
        return now() < last.normalize() + DAY_FINAL
    close = last.normalize() + pd.Timedelta(hours=15, minutes=30)
    return now() < min(last + pd.Timedelta(bar), close)


# ── NSE index members ────────────────────────────────────────────────────────
def members(index: str) -> dict:
    """{isin: symbol} for "nifty50" or "nifty500", live from NSE (refreshed daily).
    If NSE cannot be reached, the last list that was downloaded is used."""
    file = STORE / f"{index}.csv"
    fresh = file.exists() and _time.time() - file.stat().st_mtime < 86400
    if not fresh:
        for host in NSE_HOSTS:
            try:
                r = requests.get(f"{host}/ind_{index}list.csv", headers=HEADERS, timeout=20)
                if r.ok and "ISIN Code" in r.text[:200]:
                    file.write_text(r.text, encoding="utf-8")
                    break
            except requests.RequestException:
                continue
        else:
            if file.exists():
                file.touch()                # NSE unreachable: keep this list, try again tomorrow
    if not file.exists():
        raise DataError(f"Could not download the {index} list from NSE")
    df = pd.read_csv(io.StringIO(file.read_text(encoding="utf-8")))
    df = df[~df["Symbol"].str.startswith("DUMMY")].sort_values("Symbol")
    return dict(zip(df["ISIN Code"].str.strip(), df["Symbol"].str.strip()))
