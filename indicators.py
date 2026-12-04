# =============================================================================
# indicators.py  —  NIFTY BREAKOUT TRACKER  |  Technical indicators
# =============================================================================
# Small, dependency-light wrappers over pandas so the screener reads cleanly.
# =============================================================================
import pandas as pd


def rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI(period). Returns a Series aligned to `closes`."""
    delta = closes.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder smoothing == EMA with alpha = 1/period.
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - (100 / (1 + rs))
    # If avg_loss == 0 (only gains) RSI is 100.
    out = out.where(avg_loss != 0, 100.0)
    return out


def ema(closes: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    return closes.ewm(span=period, min_periods=period, adjust=False).mean()


def last_valid(series: pd.Series):
    """Most recent non-NaN value, or None."""
    s = series.dropna()
    return float(s.iloc[-1]) if len(s) else None


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10) -> pd.Series:
    """Wilder's Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    """Wilder's ADX with its directional indicators → (adx, plus_di, minus_di)."""
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = atr(high, low, close, period)                       # Wilder-smoothed TR
    smooth = lambda s: s.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * smooth(plus_dm) / tr
    minus_di = 100 * smooth(minus_dm) / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return smooth(dx), plus_di, minus_di


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int = 10, mult: float = 3.0) -> pd.Series:
    """SuperTrend direction: +1 = GREEN (bullish), -1 = RED (bearish), NaN early.

    Standard ATR-band SuperTrend. Returns just the trend direction series, which
    is what the strategy needs (a RED→GREEN flip = +1 after a -1).
    """
    a = atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper = (hl2 + mult * a).values
    lower = (hl2 - mult * a).values
    c = close.values
    n = len(c)
    fu = [float("nan")] * n   # final upper band
    fl = [float("nan")] * n   # final lower band
    d = [float("nan")] * n    # direction
    started = False
    for i in range(n):
        if upper[i] != upper[i]:   # ATR still NaN (NaN != NaN)
            continue
        if not started:
            fu[i], fl[i], d[i] = upper[i], lower[i], 1.0
            started = True
            continue
        pu, pl, pc = fu[i - 1], fl[i - 1], c[i - 1]
        fu[i] = upper[i] if (upper[i] < pu or pc > pu) else pu
        fl[i] = lower[i] if (lower[i] > pl or pc < pl) else pl
        if c[i] > pu:
            d[i] = 1.0
        elif c[i] < pl:
            d[i] = -1.0
        else:
            d[i] = d[i - 1]
    return pd.Series(d, index=close.index)
