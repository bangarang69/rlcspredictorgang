"""Tests for the offseason event watch (src/event_watch.py), with no network calls."""
from datetime import date

from src.event_watch import candidate_pages, date_range, decide, event_root, message, upcoming_events

ROOT = "Rocket League Championship Series/Club Championship/2027"
TODAY = date(2026, 12, 14)


def box(sdate, tier=1, name=""):
    return f"{{{{Infobox league\n|name={name}\n|liquipediatier={tier}\n|sdate={sdate}\n|edate=\n}}}}\nText"


def test_date_range_handles_unknown_parts():
    assert date_range("2027-02-05") == (date(2027, 2, 5), date(2027, 2, 5))
    assert date_range("2027-12-??") == (date(2027, 12, 1), date(2027, 12, 31))
    assert date_range("2027-??-??") == (date(2027, 1, 1), date(2027, 12, 31))
    assert date_range("") is None and date_range(None) is None


def test_event_root_and_candidates():
    assert event_root(f"{ROOT}/Major 1/Europe") == f"{ROOT}/Major 1"
    titles = [f"{ROOT}/Major 1", f"{ROOT}/Major 1/Europe", f"{ROOT}/Major 1/Europe/Open 1",
              f"{ROOT}/Major 1/Statistics", "Rocket League Championship Series/2025/Worlds",
              "Rocket League Championship Series/2026/Major 2", f"{ROOT}"]
    assert candidate_pages(titles, TODAY, ["Statistics"]) == [
        f"{ROOT}/Major 1", f"{ROOT}/Major 1/Europe", "Rocket League Championship Series/2026/Major 2"]


def test_upcoming_events_keeps_future_tiered_events_grouped_by_event():
    pages = [(f"{ROOT}/Kick-Off", box("2026-11-20")),                      # over
             (f"{ROOT}/Major 1", box("2027-02-??", name="RLCS Major 1")),
             (f"{ROOT}/Major 1/Europe", box("2027-01-16")),                 # regional starts first
             (f"{ROOT}/Showmatch", box("2027-01-02", tier=4)),               # tier not tracked
             (f"{ROOT}/Major 2", "no infobox here")]
    events = upcoming_events(pages, {1, 2}, TODAY)
    assert list(events) == [f"{ROOT}/Major 1"]
    e = events[f"{ROOT}/Major 1"]
    assert e["name"] == "RLCS Major 1" and e["earliest"] == "2027-01-16" and e["start"] == "2027-01-16"
    assert e["url"].startswith("https://liquipedia.net/rocketleague/Rocket_League_Championship_Series/")


def test_decide_announces_once_and_resumes_shortly_before_start():
    events = {"A": {"title": "A", "name": "A", "start": "2027-01-20", "earliest": "2027-01-20", "url": ""}}
    new, resume = decide(events, [], TODAY, 3)
    assert [e["title"] for e in new] == ["A"] and not resume
    new, resume = decide(events, ["A"], date(2027, 1, 17), 3)
    assert new == [] and resume


def test_message_names_the_event():
    title, body = message([{"name": "RLCS Major 1", "start": "2027-01-16", "url": "u"}], 3)
    assert "RLCS Major 1" in title and "2027-01-16" in title and "[RLCS Major 1](u)" in body


def test_rate_limited_day_is_reported_as_blocked(tmp_path, monkeypatch):
    """Liquipedia's 429 (an IP block) ends the day's check quietly, with blocked=true for the workflow."""
    import src.event_watch as ew
    from src.ingest.http_client import RateLimited

    def refuse(cfg, today):
        raise RateLimited("https://liquipedia.net/rocketleague/api.php refused 1 attempts with HTTP 429")

    out = tmp_path / "github_output"
    monkeypatch.setattr(ew, "fetch_upcoming", refuse)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    ew.main()
    assert out.read_text(encoding="utf-8").splitlines() == ["announce=false", "resume=false", "blocked=true"]
