# =============================================================================
# app.py  —  BONANZA STRATEGY TRACKER  (Streamlit, live data, no database)
# =============================================================================
#   Run:  streamlit run app.py
#
#   market.py      live prices (Yahoo Finance) and index members (NSE)
#   strategies/    one file per strategy — all trading rules live there
#   store.py       the few things you enter yourself (data/ folder)
# =============================================================================
import pandas as pd
import streamlit as st

import market
import store
from strategies import (bb_rsi, ema_breakout, etf_breakout, fifteen_day, gold_switch,
                        mip12_momentum, monthly_rsi, n50_52w_breakout, rsi_reversal,
                        six_month_breakout, vwap_reversion)

st.set_page_config("Bonanza Strategy Tracker", "📈", layout="wide")


# ── data (cached so switching pages is instant) ──────────────────────────────
LOADERS = {
    "six":    six_month_breakout.dashboard,
    "rsi4h":  rsi_reversal.dashboard,
    "ema":    ema_breakout.dashboard,
    "etf":    etf_breakout.dashboard,
    "mrsi50": monthly_rsi.dashboard,
    "n52":    n50_52w_breakout.dashboard,
    "gold":   gold_switch.dashboard,
    "bb":     bb_rsi.dashboard,
    "vwap":   vwap_reversion.dashboard,
    "mrsi500": lambda: monthly_rsi.dashboard("nifty500"),
    "mip12":  mip12_momentum.dashboard,
}


@st.cache_data(ttl=55, show_spinner="Loading live prices…")
def load(name):
    return LOADERS[name]()


@st.cache_data(ttl=900, show_spinner="Loading live prices for 500 stocks (about 20 seconds)…")
def load_500(name):
    return LOADERS[name]()


# ── display helpers ──────────────────────────────────────────────────────────
PRICE, PCT, NUM, INT = "{:,.2f}", "{:+.2f}%", "{:.2f}", "{:,.0f}"
GOOD = {"OPEN": "#3b82f6", "TARGET": "#22c55e", "STOP": "#ef4444", "WIN": "#22c55e",
        "LOSS": "#ef4444", "BUY": "#22c55e", "SELL": "#ef4444", "LONG": "#22c55e",
        "SHORT": "#ef4444", "✓": "#22c55e", "✗": "#ef4444"}


def _cell(v):
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, pd.Timestamp):
        return str(v)[:16].removesuffix(" 00:00")
    return v


def _colour(v):
    if isinstance(v, str):
        return f"color: {GOOD[v]}" if v in GOOD else ""
    return "" if pd.isna(v) or v == 0 else f"color: {'#22c55e' if v > 0 else '#ef4444'}"


def table(rows, cols, empty="Nothing to show right now."):
    """cols: {field: "Label"} or {field: ("Label", number format)}."""
    if not rows:
        st.info(empty)
        return
    labels, fmt, paint = {}, {}, []
    for key, c in cols.items():
        label, f = c if isinstance(c, tuple) else (c, None)
        labels[key] = label
        if f:
            fmt[label] = f
        if f == PCT or not f:
            paint.append(label)
    df = pd.DataFrame([{labels[k]: _cell(r.get(k)) for k in cols} for r in rows])
    for label in df:
        df[label] = (pd.to_numeric(df[label], errors="coerce") if label in fmt
                     else df[label].map(lambda v: "" if v is None or v != v else v))
    st.dataframe(df.style.format(fmt, na_rep="–").map(_colour, subset=paint),
                 hide_index=True, use_container_width=True,
                 height=min(38 + 35 * len(df), 600))


def metrics(*items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, "–" if value is None else value, border=True)


def pct(v):
    return None if v is None else f"{v:+.2f}%"


def record(trades, field="return_pct"):
    """Win rate and returns over finished trades, ready for metrics()."""
    r = [t[field] for t in trades if t.get(field) is not None]
    return (("Closed trades", len(r)),
            ("Win rate", f"{sum(x > 0 for x in r) / len(r):.0%}" if r else None),
            ("Avg per trade", pct(sum(r) / len(r)) if r else None),
            ("Total return", pct(sum(r)) if r else None))


def split(trades, live=("OPEN", "PENDING")):
    return ([t for t in trades if t["status"] in live],
            [t for t in trades if t["status"] not in live])


def flat(data, **extra):
    """Every trade of every instrument in one list, newest entry first."""
    rows = [{**t, "symbol": d["symbol"], **{k: d.get(v) for k, v in extra.items()}}
            for d in data for t in d["trades"]]
    return sorted(rows, key=lambda t: str(t.get("entry_date") or t.get("entry_time") or "9"),
                  reverse=True)


def missing(stocks):
    names = [s["symbol"] for s in stocks if s.get("insufficient")]
    if names:
        st.caption(f"Not enough price history yet ({len(names)}): {', '.join(names[:15])}"
                   + (" …" if len(names) > 15 else ""))


# ── pages ────────────────────────────────────────────────────────────────────
TRADE = {"symbol": "Stock", "signal_date": "Signal", "entry_date": "Entry date",
         "entry_price": ("Entry", PRICE), "exit_date": "Exit date",
         "exit_price": ("Exit / Live", PRICE), "return_pct": ("Return", PCT)}


def six_month():
    d = load("six")
    n = d["nifty"]
    firing = [s for s in d["stocks"] if s["signal"]]
    open_t, closed = split(d["trades"])
    metrics(("Signals now", len(firing)), ("Open trades", len(open_t)),
            ("Nifty 50 trend", "Bullish" if n["bullish"] else "Bearish"), ("Nifty RSI", f"{n['rsi']:.1f}"))
    cols = {"symbol": "Stock", "signal_date": "Signal", "entry_time": "Entry time",
            "entry_price": ("Entry", PRICE), "target": ("Target", PRICE), "stop": ("Stop", PRICE),
            "last_price": ("Exit / Live", PRICE), "return_pct": ("Return", PCT),
            "max_up": ("Max up", PCT), "max_down": ("Max down", PCT), "status": "Status"}
    a, b, c = st.tabs(["Screener", "Open trades", "History (1 year)"])
    with a:
        table([s for s in d["stocks"] if not s["insufficient"]],
              {"symbol": "Stock", "signal": "BUY signal", "live": ("Live price", PRICE),
               "close": ("Last close", PRICE), "high_126": ("126d high", PRICE), "rsi": ("RSI", NUM),
               "vol_ratio": ("Volume ×", NUM), "breakout": "6-month breakout",
               "volume": "Volume > 2×", "momentum": "RSI > 60", "macro": "Nifty bullish",
               "rel_strength": "RSI > Nifty RSI"})
        missing(d["stocks"])
    with b:
        table(open_t, cols, "No open trades.")
    with c:
        metrics(*record(closed))
        table(closed, {**cols, "exit_time": "Exit time"})


def fifteen():
    p = fifteen_day
    d = p.dashboard()
    s = p.summary(d["active"])
    metrics(("Active stocks", s["count"]), ("In profit", s["in_profit"]),
            ("Weighted return", pct(s["weighted"])), ("Nifty 500", pct(s["bench"])),
            ("vs Nifty 500", pct(s["alpha"])))
    cols = {"symbol": "Stock", "allocation": ("Alloc %", NUM), "entry_time": "Bought",
            "entry_price": ("Entry", PRICE), "stop": (f"Stop −{p.STOP_PCT:.0f}%", PRICE),
            "last_price": ("Exit / Live", PRICE), "return_pct": ("Return", PCT),
            "max_up": ("Max up", PCT), "max_down": ("Max down", PCT), "status": "Status"}
    a, b, c = st.tabs(["Active positions", "Upload portfolio", "History"])
    with a:
        table(d["active"], cols, "No active positions. Upload a portfolio to start.")
    with b:
        with st.form("upload", clear_on_submit=True):
            file = st.file_uploader("Excel with a symbol column and an allocation % column", "xlsx")
            day = st.date_input("Buy at 2:00 pm on", market.now().date(),
                                max_value=market.now().date())
            go = st.form_submit_button("Start tracking", type="primary")
        if go and not file:
            st.warning("Choose an Excel file first.")
        elif go:                                    # save, redraw with the new stocks, then report
            st.session_state.added = {**p.add(p.read_excel(file), day), "day": day}
            st.rerun()
        r = st.session_state.pop("added", None)
        if r:
            st.success(f"{r['added']} stocks added for {r['day']:%d %b %Y}.")
            if r["dup"]:
                st.info("Already being tracked: " + ", ".join(r["dup"]))
            if r["unknown"]:
                st.warning("No live price found, skipped: " + ", ".join(r["unknown"]))
        st.download_button("Download sample Excel", p.sample(), "15day_sample.xlsx")
        if d["active"]:
            with st.popover("Remove active positions"):
                st.write("This removes every active position. History is kept.")
                if st.button("Remove them", type="primary"):
                    p.clear_active()
                    st.rerun()
    with c:
        h = p.summary(d["closed"])
        metrics(*record([t for t in d["closed"] if not t["benchmark"]])[:3],
                ("Weighted return", pct(h["weighted"])))
        table(d["closed"], {**cols, "exit_time": "Sold"}, "No finished positions yet.")


def rsi_4h():
    d = load("rsi4h")
    clock = lambda rows, *keys: [{**r, **{k: (r[k] or "").replace("08:00", "09:15")[:16]
                                          for k in keys}} for r in rows]
    trades = clock(flat(d), "signal_time", "entry_time", "exit_time")
    open_t, closed = split(trades)
    metrics(("Open trades", len(open_t)), *((f"{x['symbol']} RSI", x["last_rsi"]) for x in d))
    cols = {"symbol": "Index", "signal_time": "RSI < 30 candle", "entry_time": "Entry time",
            "entry_price": ("Entry", PRICE), "exit_time": "Exit time",
            "exit_price": ("Exit / Live", PRICE), "points": ("Points", NUM),
            "return_pct": ("Return", PCT), "status": "Status"}
    a, b, c = st.tabs(["Open trades", "4-hour candles", "History"])
    with a:
        table(open_t, cols, "No open trades.")
    with b:
        for x in d:
            st.subheader(x["name"])
            table(clock(x["bar_rows"], "time"),
                  {"time": "Candle", "open": ("Open", PRICE), "high": ("High", PRICE),
                   "low": ("Low", PRICE), "close": ("Close", PRICE), "rsi": ("RSI(10)", NUM),
                   "tag": "Zone"})
    with c:
        metrics(*record(closed))
        table(closed, cols, "No closed trades in the last 60 sessions.")


def ema():
    d = load("ema")
    exits = store.load("ema_exits", {})
    cols = {"symbol": "Index", "side": "Side", "trigger_time": "Setup candle",
            "trigger": ("Break level", PRICE), "entry_time": "Entry time",
            "entry_price": ("Entry", PRICE)}
    open_t, closed = [], []
    for x in d:
        for i, f in enumerate(x["flips"]):                    # newest first; 0 = current leg
            row = {**f, "symbol": x["symbol"]}
            key = f"{x['symbol']}|{f['entry_time']}"
            # A leg ends when the next flip starts, or earlier if you exited it by hand.
            end = exits.get(key) or (None if i == 0 else
                                     {"price": x["flips"][i - 1]["entry_price"],
                                      "time": x["flips"][i - 1]["entry_time"]})
            px = end["price"] if end else x["last_price"]
            sign = 1 if f["side"] == "BUY" else -1
            row.update(key=key, exit_price=px, exit_time=end and end["time"],
                       return_pct=round(sign * (px / f["entry_price"] - 1) * 100, 2),
                       manual=key in exits)
            (closed if end else open_t).append(row)
    metrics(*((f"{x['name']} ({x['position']})", f"{x['last_price']:,.2f}") for x in d),
            ("Open P&L", pct(sum(r["return_pct"] for r in open_t)) if open_t else None))
    a, b, c = st.tabs(["Current position", "30-min candles", "History"])
    with a:
        table(open_t, {**cols, "exit_price": ("Live", PRICE), "return_pct": ("Unrealised", PCT)},
              "No open position.")
        for r in open_t:
            if st.button(f"Exit {r['symbol']} {r['side']} now at {r['exit_price']:,.2f}", key=r["key"]):
                store.save("ema_exits", {**exits, r["key"]: {
                    "price": r["exit_price"], "time": str(market.now())[:16]}})
                st.rerun()
    with b:
        for x in d:
            st.subheader(x["name"])
            table(x["bar_rows"], {"time": "Candle", "open": ("Open", PRICE), "high": ("High", PRICE),
                                  "low": ("Low", PRICE), "close": ("Close", PRICE),
                                  "ema": (f"{ema_breakout.EMA_LEN} EMA", PRICE), "side": "Candle vs EMA"})
    with c:
        metrics(*record(closed))
        table(closed, {**cols, "exit_time": "Exit time", "exit_price": ("Exit", PRICE),
                       "return_pct": ("Return", PCT), "manual": "Exited by hand"})
        for r in closed:
            current = any(x["flips"] and r["entry_time"] == x["flips"][0]["entry_time"]
                          and r["symbol"] == x["symbol"] for x in d)
            if r["manual"] and current and st.button(f"Undo manual exit: {r['symbol']}", key=r["key"]):
                store.save("ema_exits", {k: v for k, v in exits.items() if k != r["key"]})
                st.rerun()


def etf():
    d = load("etf")
    trades = flat(d, name="name")
    open_t, closed = split(trades)
    now_ = [x["symbol"] for x in d if x.get("signal_now")]
    metrics(("Signals now", len(now_)), ("Open / pending", len(open_t)), *record(closed)[1:])
    cols = {**TRADE, "symbol": "ETF", "name": "Sector", "status": "Status"}
    a, b, c = st.tabs(["Open trades", "All ETFs", "History"])
    with a:
        table(open_t, cols, "No open trades.")
    with b:
        rows = [{**x, **{k: x["bar_rows"][0][k] for k in ("breakout", "trend", "momentum")}}
                for x in d if not x["insufficient"]]
        table(rows, {"symbol": "ETF", "name": "Sector", "signal_now": "BUY signal",
                     "last_close": ("Live price", PRICE), "high_prev": ("21d high", PRICE),
                     "sma": ("50 SMA", PRICE), "rsi": ("RSI", NUM), "breakout": "Breakout",
                     "trend": "Trend", "momentum": "RSI > 60", "in_position": "In position"})
        missing(d)
    with c:
        metrics(*record(closed))
        table(closed, cols)


def monthly(data, bench):
    open_t, closed = split(flat(data))
    sig = [s for s in data if s["signal_now"]]
    metrics(("Signals now", len(sig)), ("Open trades", len(open_t)), *record(closed)[:3])
    cols = {**TRADE, "hold_days": ("Days held", INT), "status": "Status"}
    a, b, c = st.tabs(["Signals & open trades", "All stocks", "History"])
    with a:
        st.subheader("Signals now")
        table(sig, {"symbol": "Stock", "last_close": ("Live price", PRICE)}, "No signals right now.")
        st.subheader("Open trades")
        table(open_t, cols, "No open trades.")
    with b:
        table([s for s in data if not s["insufficient"]],
              {"symbol": "Stock", "signal_now": "BUY signal", "last_close": ("Live price", PRICE),
               "nifty_ok": f"{bench} > 200 EMA", "rs_ok": f"Beats {bench} (63d)",
               "vol_ok": "Volume > 1.5×", "in_position": "In position"})
        missing(data)
    with c:
        metrics(*record(closed))
        table(closed, cols)


def breakout_52w():
    d = load("n52")
    open_t, closed = split(sorted(d["trades"], key=lambda t: t["entry_date"], reverse=True))
    pf = d["portfolio"]
    metrics(("Orders to place", len(d["pending"])), ("Open positions", f"{pf['open']} / {pf['slots']}"),
            ("Closed trades", len(closed)), ("Portfolio CAGR", pct(pf["cagr"])),
            ("Max drawdown", pct(pf["max_dd"])))
    cols = {**TRADE, "stop": ("Stop", PRICE), "target": ("Target", PRICE), "surge": ("Volume ×", NUM),
            "pnl": ("P&L ₹", INT), "hold_days": ("Days held", INT), "status": "Status"}
    a, b, c = st.tabs(["Orders & positions", "All stocks", "History"])
    with a:
        st.subheader("Buy stop-limit orders for the next session")
        table(d["pending"], {"symbol": "Stock", "signal_date": "Signal", "trigger": ("Trigger", PRICE),
                             "limit": ("Limit", PRICE), "cancel_above": ("Cancel if open above", PRICE),
                             "surge": ("Volume ×", NUM), "in_slots": "Slot free"}, "No orders to place.")
        st.subheader("Open positions")
        table(open_t, cols, "No open positions.")
    with b:
        table([s for s in d["stocks"] if not s["insufficient"]],
              {"symbol": "Stock", "signal": "BUY signal", "last_close": ("Live price", PRICE),
               "hh": ("52-week high", PRICE), "c_break": "Breaks 52w high",
               "c_trend": "Close > EMA50 > EMA200", "surge": ("Volume ×", NUM),
               "c_vol": "Volume ≥ 1.5×", "in_position": "In position"})
        missing(d["stocks"])
    with c:
        metrics(*record(closed))
        table(closed, cols)


def mip12():
    d = load_500("mip12")
    if not d["stocks"]:
        st.error("Nifty 500 index prices are not available right now.")
        return
    pf, mk = d["portfolio"], d["market"]
    closed = [t for t in d["trades"] if t["status"] != "OPEN"]
    closed.sort(key=lambda t: t["exit_date"], reverse=True)
    metrics(("Market filter", "ON" if mk["ok"] else "OFF"),
            ("Holdings", f"{pf['open']} / {pf['slots']}"), ("Next rebalance", f"{pd.Timestamp(mk['next_rebalance']):%d %b}"),
            ("Portfolio CAGR", pct(pf["cagr"])), ("Nifty 500 CAGR", pct(pf["bench_cagr"])))
    a, b, c, e = st.tabs(["Holdings", "Rebalance preview", "All stocks", "History"])
    with a:
        table(d["holdings"], {"symbol": "Stock", "entry_date": "Entry date", "entry_price": ("Entry", PRICE),
                              "last_price": ("Live", PRICE), "return_pct": ("Return", PCT),
                              "pnl": ("P&L ₹", INT), "rank": ("Rank now", INT), "rank_in": ("Rank at entry", INT),
                              "hold_days": ("Days held", INT), "action": "Next rebalance"})
    with b:
        st.caption(f"What a rebalance would do at the latest prices ({d['last_date']}).")
        st.markdown(f"**Buy:** {', '.join(d['buys_now']) or 'nothing'}")
        st.markdown(f"**Sell:** {', '.join(d['sells_now']) or 'nothing'}")
        table(d["ranking"], {"rank": ("Rank", INT), "symbol": "Stock", "close": ("Live price", PRICE),
                             "ret": ("252d return", PCT), "volar": ("Volar", NUM), "action": "Action"})
    with c:
        table([s for s in d["stocks"] if not s["insufficient"]],
              {"symbol": "Stock", "rank": ("Rank", INT), "last_close": ("Live price", PRICE),
               "c_retr": "≥ 50% of 52w high", "c_trend": "> 200 EMA", "c_rel": "Ratio > 200 EMA",
               "volar": ("Volar", NUM)})
        missing(d["stocks"])
    with e:
        metrics(*record(closed)[:3])
        table(closed, {"symbol": "Stock", "entry_date": "Entry date", "entry_price": ("Entry", PRICE),
                       "exit_date": "Exit date", "exit_price": ("Exit", PRICE), "return_pct": ("Return", PCT),
                       "pnl": ("P&L ₹", INT), "rank_in": ("Rank in", INT), "rank_out": ("Rank out", INT),
                       "hold_days": ("Days held", INT), "status": "Exit reason"})


def gold():
    d = load("gold")
    if not d["ok"]:
        st.error(d["error"])
        return
    cur, s = d["current"], d["stats"]
    metrics(("Holding now", cur and cur["asset"]), ("Live P&L", cur and pct(cur["unrealized_pct"])),
            ("Nifty 50", f"{d['index_close']:,.2f}"), ("Closed switches", s["count"]),
            ("Total return", pct(s["total_return"])))
    a, b, c = st.tabs(["Current position", "Signal days", "History"])
    with a:
        table([cur] if cur else [], {"asset": "Holding", "signal": "Triggered by", "entry_date": "Entry date",
                                     "entry_price": ("Entry", PRICE), "live_price": ("Live", PRICE),
                                     "unrealized_pct": ("Unrealised", PCT), "days_held": ("Days", INT)})
    with b:
        table(d["bars"], {"date": "Date", "index_close": ("Nifty close", PRICE), "ema": ("21 EMA", PRICE),
                          "sma": ("65 SMA", PRICE), "spread": ("EMA − SMA", NUM), "target": "Hold",
                          "signal": "Signal"})
    with c:
        metrics(*record(d["trades"]))
        table(d["trades"], {"asset": "Held", "signal": "Triggered by", "entry_date": "Entry date",
                            "entry_price": ("Entry", PRICE), "exit_date": "Exit date",
                            "exit_price": ("Exit", PRICE), "return_pct": ("Return", PCT),
                            "days_held": ("Days", INT)})


def bb():
    d = load("bb")
    open_t, closed = split(flat(d))
    sig = [s["symbol"] for s in d if s["buy_now"]]
    rets = [t["return_pct"] for t in open_t]
    metrics(("Buy signals now", len(sig)), ("Open positions", len(open_t)),
            ("In profit", sum(r > 0 for r in rets)),
            ("Avg unrealised", pct(sum(rets) / len(rets)) if rets else None))
    if sig:
        st.success("BUY now: " + ", ".join(sig))
    cols = {"symbol": "Stock", "entry_date": "Entry time", "entry_price": ("Entry", PRICE),
            "exit_date": "Exit / Live time", "exit_price": ("Exit / Live", PRICE),
            "return_pct": ("Return", PCT), "held": ("Candles held", INT)}
    a, b, c = st.tabs(["Open positions", "All stocks", "History"])
    with a:
        table(open_t, cols, "No open positions.")
    with b:
        table([s for s in d if not s["insufficient"]],
              {"symbol": "Stock", "buy_now": "BUY signal", "last_close": ("Live price", PRICE),
               "rsi": ("RSI(5)", NUM), "bb_lower": ("Lower band", PRICE), "bb_upper": ("Upper band", PRICE),
               "in_position": "In position"})
        missing(d)
    with c:
        metrics(*record(closed))
        table(closed, cols)


def vwap():
    d = load("vwap")
    for x in d:
        if x.get("error"):
            st.error(f"{x['name']}: {x['error']}")
    d = [x for x in d if x["bars"]]
    metrics(*((x["name"], f"{x['last_close']:,.2f}") for x in d),
            ("Open positions", sum(bool(x["current"]) for x in d)))
    a, b, c = st.tabs(["Current position", "30-min candles", "History"])
    with a:
        table([{**x["current"], "symbol": x["name"]} for x in d if x["current"]],
              {"symbol": "Index", "side": "Side", "entry_time": "Entry time", "entry_price": ("Entry", PRICE),
               "sl": ("Stop", PRICE), "remaining_pct": ("Left %", INT), "live_price": ("Live", PRICE),
               "unrealized_points": ("Points", NUM), "exit_desc": "Booked so far"}, "No open position.")
    with b:
        for x in d:
            st.subheader(x["name"])
            table(x["bar_rows"], {"time": "Candle", "open": ("Open", PRICE), "high": ("High", PRICE),
                                  "low": ("Low", PRICE), "close": ("Close", PRICE), "vwap": ("VWAP", PRICE),
                                  "sma": ("14 SMA", PRICE), "atr": ("ATR", NUM), "setup": "Setup"})
    with c:
        for x in d:
            s = x["stats"]
            st.subheader(x["name"])
            metrics(("Trades", s["count"]), ("Win rate", f"{s['win_rate']:.0f}%"),
                    ("Net points", f"{s['total_points']:+,.0f}"), ("Profit factor", s["profit_factor"]),
                    ("Max drawdown (pts)", f"{s['max_dd']:,.0f}"))
            table(x["trades"], {"side": "Side", "entry_time": "Entry time", "entry_price": ("Entry", PRICE),
                                "sl": ("Stop", PRICE), "exit_time": "Exit time", "exit_desc": "Exits",
                                "net_points": ("Points", NUM), "net_pct": ("Return", PCT), "result": "Result"})


# ── navigation: (url, title, subtitle, rules, page) ──────────────────────────
PAGES = [
    ("six-month-breakout", "6-Month Breakout", "Nifty 50 stocks · daily",
     "**Buy** when all are true on the daily close: close above the highest high of the prior 126 days · "
     "volume above 2× the 20-day average · RSI(14) above 60 · Nifty 50 above its 50 EMA · stock RSI above "
     "Nifty RSI. Entry is 10:00 am the next trading day.\n\n**Exit** at +10%, −10% or after 25 days.", six_month),
    ("15-day-tracker", "15-Day Tracker · 5% SL", "Upload portfolio · buy 2 pm · 5% stop",
     "Each uploaded stock is bought at 2:00 pm on the chosen day.\n\n**Exit** if it falls 5% below entry, "
     "otherwise at 2:00 pm on day 15 (the buy day is day 1).", fifteen),
    ("4h-rsi-reversal", "4H RSI Reversal", "Nifty 50, Bank Nifty, Midcap Select · long",
     "**Buy** at the next candle's open after a 4-hour candle closes with RSI(10) below 30.\n\n**Exit** at the "
     "next open after RSI(10) closes above 40, or after 10 candles. No stop-loss.", rsi_4h),
    ("ema-breakout", f"30-min {ema_breakout.EMA_LEN}-EMA Breakout", "Nifty 50 · Bank Nifty · flips BUY / SELL",
     "**Buy** when a 30-min candle sits fully above the EMA and the very next candle closes above its high. "
     "**Sell** is the mirror image. Always in the market: each flip closes the previous leg.", ema),
    ("etf-breakout", "ETF Breakout", "12 ETFs · daily · long",
     "**Buy** at the next open when the close is above the prior 21-day high and the 50 SMA, with RSI(14) "
     "above 60.\n\n**Exit** at +5% or −5%.", etf),
    ("monthly-rsi", "Monthly RSI Momentum", "Nifty 50 stocks · long",
     "**Buy** mid-month when the monthly RSI(14) crosses above 70, Nifty 50 is above its 200 EMA, the stock beat "
     "Nifty 50 over 63 days, and volume is above 1.5× its 50-day average.\n\n**Exit** at +50%, −15% or after "
     "126 trading days.", lambda: monthly(load("mrsi50"), "Nifty 50")),
    ("monthly-rsi-500", "Monthly RSI Momentum · N500", "Nifty 500 stocks · long",
     "Same rules as Monthly RSI Momentum, on the Nifty 500, measured against the Nifty 500 index.",
     lambda: monthly(load_500("mrsi500"), "Nifty 500")),
    ("52-week-breakout", "Nifty 50 52-Week Breakout", "Nifty 50 stocks · 10 slots · long",
     "**Signal** when high and close break the prior 252-day high, close > EMA50 > EMA200, and volume is at least "
     "1.5× the 20-day average. A buy stop-limit order is placed for the next day, cancelled if it opens more "
     "than 2% above the signal high.\n\n**Exit** at +30%, −10% or after 63 trading days.", breakout_52w),
    ("mip-12", "MIP-12 Momentum Portfolio", "Nifty 500 · top 20 by Volar · monthly",
     "Each month, hold the top 20 stocks by Volar (252-day return ÷ volatility) that are within 50% of their "
     "52-week high, above their 200 EMA, and stronger than the Nifty 500. New buys only when the Nifty 500 is above "
     "its 20 EMA.\n\n**Exit** when a stock's rank falls below 40 or it stops passing the filters.", mip12),
    ("nifty-gold-switch", "NIFTY ↔ Gold Switch", "21 EMA / 65 SMA · NIFTYBEES ⇄ GOLDBEES",
     "Hold NIFTYBEES while the Nifty 50's 21 EMA is above its 65 SMA, otherwise hold GOLDBEES. A switch is made at "
     "the next day's open.", gold),
    ("bb-rsi-reversal", "BB + RSI Reversal (Intraday)", "Nifty 50 stocks · 15-min · long",
     "**Buy** when RSI(5) crosses above 50 while the close is below the lower Bollinger band (200, 2).\n\n**Exit** "
     "when RSI(5) crosses below 50 while the close is above the upper band.", bb),
    ("vwap-reversion", "VWAP Mean-Reversion (Intraday)", "Nifty 50 · Bank Nifty · 30-min",
     "**Long** when the close is below VWAP and above the 14 SMA; **short** is the mirror image. Stop 1.5 ATR. Book "
     "40% at VWAP, the rest at 2 ATR. No new entries after 3:00 pm; everything is closed by 3:15 pm.\n\nAn index has "
     "no volume, so VWAP here is the day's average price.", vwap),
]


def make_page(title, subtitle, rules, body):
    def page():
        st.title(title)
        st.caption(subtitle)
        with st.expander("Strategy rules"):
            st.markdown(rules)

        @st.fragment(run_every=60 if auto and market_open else None)
        def live():
            try:
                body()
            except market.DataError as e:
                st.error(f"Live data is not available right now. {e}. Press **Refresh now** to try again.")
        live()
    return page


now = market.now()
market_open = now.weekday() < 5 and "09:15" <= f"{now:%H:%M}" <= "15:45"
nav = st.navigation({"Strategies": [
    st.Page(make_page(title, sub, rules, body), title=title, url_path=url, default=i == 0)
    for i, (url, title, sub, rules, body) in enumerate(PAGES)]})

with st.sidebar:
    if st.button("Refresh now", use_container_width=True):
        market.clear_cache()
        st.cache_data.clear()
    auto = st.toggle("Auto-refresh every minute", True, help="Runs while the market is open.")
    st.caption(f"Market {'open' if market_open else 'closed'} · {now:%d %b %Y, %I:%M %p} IST\n\n"
               "Prices: Yahoo Finance · Index members: NSE")
nav.run()
