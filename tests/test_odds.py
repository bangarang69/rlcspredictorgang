"""Bookmaker odds (src/odds.py): budget and schedule, and matching OddsPapi fixtures to Liquipedia matches."""
from datetime import datetime, timezone

from src.common import load_config
from src.odds import Budget, due, match_odds, same_team

NOW = datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc)
CFG = load_config()


def test_team_names():
    assert same_team("NRG", "NRG Esports") == 1.0
    assert same_team("Team Vitality", "Vitality") == 1.0
    assert same_team("Gen.G Mobil1 Racing", "Gen.G") == 1.0
    assert same_team("Ninjas in Pyjamas", "NIP") == 1.0
    assert same_team("Team Falcons", "Team Vision") < CFG["odds"]["min_name_similarity"]
    assert same_team("PWR", "PCS Stride") < CFG["odds"]["min_name_similarity"]


def fixture(fid, start, t1, t2, p1, p2):
    return {"fixture_id": fid, "start": start, "team1": t1, "team2": t2, "odds": {"pinnacle": {"p1": p1, "p2": p2}}}


def test_matching_orients_odds_to_team_a():
    state = {"matches": [fixture("f1", "2026-12-09T21:00:00.000Z", "FUT Esports", "NRG Esports", 1.5, 2.3),
                         fixture("f2", "2026-12-09T21:00:00.000Z", "Team Vitality", "Karmine Corp", 1.2, 4.2)]}
    up = [{"match_id": "a", "date": "2026-12-09T21:00:00Z", "date_has_time": 1, "team_a_id": "NRG", "team_b_id": "FUT Esports"},
          {"match_id": "b", "date": "2026-12-09T21:30:00Z", "date_has_time": 1, "team_a_id": "Team Vitality", "team_b_id": "Karmine Corp"},
          {"match_id": "c", "date": "2026-12-12T21:00:00Z", "date_has_time": 1, "team_a_id": "Team Vitality", "team_b_id": "Karmine Corp"},
          {"match_id": "d", "date": "2026-12-09T21:00:00Z", "date_has_time": 1, "team_a_id": "PWR", "team_b_id": "Karmine Corp"}]
    m = match_odds(up, state, CFG)
    assert (m["a"][0]["odds_a"], m["a"][0]["odds_b"]) == (2.3, 1.5)       # listed the other way round: swapped
    assert (m["b"][0]["odds_a"], m["b"][0]["odds_b"]) == (1.2, 4.2)
    assert "c" not in m and "d" not in m                                    # other day / other team


def test_budget_and_schedule():
    month = NOW.strftime("%Y-%m")
    assert Budget({"month": "2026-11", "requests_used": 229}, 230, NOW).used == 0      # new month resets
    full = Budget({"month": month, "requests_used": 229}, 230, NOW)
    assert due(CFG, {}, full, NOW, force=True) == (False, f"monthly budget used (229/230 requests in {month})")
    fresh = {"fetched_at": "2026-12-09T19:00:00Z"}
    ok, why = due(CFG, fresh, Budget({}, 230, NOW), NOW, force=False)
    assert not ok and "h ago" in why
    assert due(CFG, fresh, Budget({}, 230, NOW), NOW, force=True)[0]


def test_retries_sooner_when_no_odds_and_match_close(monkeypatch):
    import src.odds as odds
    monkeypatch.setattr(odds, "upcoming_soon", lambda cfg, now, hours=None: True)
    budget = Budget({}, 230, NOW)
    empty = {"fetched_at": "2026-12-09T18:30:00Z", "matches": []}                     # 1.5 h ago, found nothing
    assert due(CFG, empty, budget, NOW, force=False) == (True, "match coming up")
    old = {"fetched_at": "2026-12-09T18:30:00Z",                                      # only matches already begun
           "matches": [fixture("f1", "2026-12-09T19:00:00.000Z", "A", "B", 1.5, 2.3)]}
    assert due(CFG, old, budget, NOW, force=False)[0]
    has = {"fetched_at": "2026-12-09T18:30:00Z",                                      # odds still to come: usual 4 h
           "matches": [fixture("f1", "2026-12-09T21:00:00.000Z", "A", "B", 1.5, 2.3)]}
    assert not due(CFG, has, budget, NOW, force=False)[0]
    monkeypatch.setattr(odds, "upcoming_soon", lambda cfg, now, hours=None: hours is None)   # match 8-48 h away
    assert not due(CFG, empty, budget, NOW, force=False)[0]
