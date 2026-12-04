# =============================================================================
# store.py  —  YOUR OWN ENTRIES, kept in small JSON files in the data/ folder
# =============================================================================
# Only two things are saved: the 15-Day Tracker portfolio you upload, and manual
# exits in the EMA Breakout. Everything else is calculated live.
# =============================================================================
import json

from market import STORE


def load(name: str, default):
    file = STORE / f"{name}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else default


def save(name: str, value):
    file = STORE / f"{name}.json"
    tmp = file.with_suffix(".tmp")                      # never leave a half-written file
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    tmp.replace(file)
