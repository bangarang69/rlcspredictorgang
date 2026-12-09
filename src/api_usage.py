"""How much of each outside API's allowance the pipeline has used, for the quota bars beside "Last updated".

Liquipedia has no daily or monthly quota. Its API terms only cap the pace: at most 1 request every 2 s
(1,800 an hour) and 1 parse request every 30 s (120 an hour). So its bar is that hourly ceiling minus the
requests this pipeline sent in the hour before now: every Liquipedia request (retries and logo downloads
included) is counted per minute in data/api_usage.json, and the page refills the bar as the hour rolls on.

OddsPapi's free plan has a monthly allowance (250 requests) that resets at 00:00 UTC on the 1st. Its numbers
live in data/odds.json (src.odds), read from OddsPapi's own /account endpoint when it answers.

data/api_usage.json is committed by the GitHub Actions run, so a layout deploy can rebuild the bars too.
"""
from __future__ import annotations

import atexit
import json
import time
from datetime import datetime, timezone

from src.common import project_path

FILE = "data/api_usage.json"
KEEP_MINUTES = 120                 # older minutes no longer matter for a 60 min window
LIQUIPEDIA_PER_HOUR = 3600 // 2    # terms: max 1 request per 2 s
LIQUIPEDIA_PARSE_PER_HOUR = 3600 // 30   # terms: max 1 parse request per 30 s


def _minute(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


class LiquipediaCounter:
    """Counts requests per UTC minute in memory and adds them to the usage file when the process ends."""

    def __init__(self):
        self.minutes: dict[str, list[int]] = {}
        atexit.register(self.save)

    def __call__(self, parse: bool = False):
        row = self.minutes.setdefault(_minute(time.time()), [0, 0])
        row[0] += 1
        row[1] += int(parse)

    def save(self):
        if not self.minutes:
            return
        path = project_path(FILE)
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        saved = state.setdefault("liquipedia", {}).setdefault("minutes", {})
        for m, (n, p) in self.minutes.items():
            old = saved.get(m, [0, 0])
            saved[m] = [old[0] + n, old[1] + p]
        cutoff = _minute(time.time() - KEEP_MINUTES * 60)
        state["liquipedia"]["minutes"] = {m: v for m, v in sorted(saved.items()) if m >= cutoff}
        state["liquipedia"]["last_run_requests"] = sum(n for n, _ in self.minutes.values())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        self.minutes = {}


_counter: LiquipediaCounter | None = None


def liquipedia_counter() -> LiquipediaCounter:
    global _counter
    if _counter is None:
        _counter = LiquipediaCounter()
    return _counter


def page_quota(odds_state: dict, cfg: dict) -> dict:
    """What the page needs to draw both bars."""
    path = project_path(FILE)
    usage = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    lp = usage.get("liquipedia", {})
    acct = odds_state.get("account") or {}
    return {
        "liquipedia": {"per_hour": LIQUIPEDIA_PER_HOUR, "parse_per_hour": LIQUIPEDIA_PARSE_PER_HOUR,
                       "minutes": [[m, n, p] for m, (n, p) in sorted(lp.get("minutes", {}).items())],
                       "last_run": lp.get("last_run_requests")},
        "oddspapi": {"limit": acct.get("request_limit") or cfg["odds"]["plan_requests_per_month"],
                     "used": acct["request_count"] if acct.get("request_count") is not None
                     else odds_state.get("requests_used", 0),
                     "month": acct.get("month") or odds_state.get("month"),
                     "budget": cfg["odds"]["monthly_request_budget"],
                     "checked_at": acct.get("checked_at") or odds_state.get("fetched_at"),
                     "from_account": acct.get("request_count") is not None,
                     "has_key": bool(odds_state)},
    }
