"""Quota bars (src/api_usage.py, src/odds.account): Liquipedia per-minute counts and OddsPapi's /account answer."""
import json
from datetime import datetime, timezone

import src.api_usage as api_usage
from src.common import load_config
from src.ingest.http_client import RateLimiter
from src.odds import find_key

CFG = load_config()


def test_liquipedia_counter_adds_to_file(tmp_path, monkeypatch):
    path = tmp_path / "api_usage.json"
    monkeypatch.setattr(api_usage, "project_path", lambda _: path)
    c = api_usage.LiquipediaCounter()
    limiter = RateLimiter(0, on_call=c)
    parse = RateLimiter(0, on_call=lambda: c(parse=True))
    for _ in range(3):
        limiter.wait()
    parse.wait()
    c.save()
    c2 = api_usage.LiquipediaCounter()   # a second process (the logos step) adds to the same minutes
    c2()
    c2.save()
    lp = json.loads(path.read_text())["liquipedia"]
    assert sum(n for n, _ in lp["minutes"].values()) == 5
    assert sum(p for _, p in lp["minutes"].values()) == 1
    assert lp["last_run_requests"] == 1
    q = api_usage.page_quota({}, CFG)
    assert q["liquipedia"]["per_hour"] == 1800 and q["liquipedia"]["parse_per_hour"] == 120
    assert q["oddspapi"]["has_key"] is False


def test_oddspapi_prefers_account_count(tmp_path, monkeypatch):
    monkeypatch.setattr(api_usage, "project_path", lambda _: tmp_path / "none.json")
    state = {"month": "2026-12", "requests_used": 12,
             "account": {"request_limit": 250, "request_count": 40, "month": "2026-12", "checked_at": "2026-12-09T20:00:00Z"}}
    o = api_usage.page_quota(state, CFG)["oddspapi"]
    assert (o["limit"], o["used"], o["from_account"]) == (250, 40, True)
    o = api_usage.page_quota({"month": "2026-12", "requests_used": 12}, CFG)["oddspapi"]
    assert (o["limit"], o["used"], o["from_account"]) == (250, 12, False)


def test_find_key_in_nested_account_answer():
    assert find_key({"data": {"plan": {"request_limit": 250, "request_count": 7}}}, "request_count") == 7
    assert find_key([{"x": 1}], "request_count") is None
