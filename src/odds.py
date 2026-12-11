"""Bookmaker odds for upcoming matches, from OddsPapi (https://oddspapi.io), shown on the Predictions tab.

    python -m src.odds            # refresh data/odds.json if a refresh is due (run_all calls this)
    python -m src.odds --force    # refresh now, whatever the schedule says (still within the monthly budget)

The free plan allows 250 requests a month and has no live odds, so a refresh is careful with requests:
one to list the next days' Rocket League fixtures, then one per bookmaker for the series-winner odds of
every tournament that has them. It only refreshes when an RLCS match is coming up, at most every
odds.refresh_hours, and never past odds.monthly_request_budget. Every run also asks OddsPapi's /account
endpoint (free: it never counts against the quota) how many requests the key has used this month, which
the page shows as the OddsPapi quota bar; if that fails, the count kept in data/odds.json is used.
The free quota resets at 00:00 UTC on the 1st of each month. Settings are under odds: in config.yaml.

The key is read from ODDSPAPI_API_KEY (.env locally, a repository secret on GitHub Actions). Without one
the step does nothing and the page shows no market odds. Free keys work with OddsPapi's v4 API, which
takes the key as a query parameter.

The odds are matched to Liquipedia's upcoming matches by start time and team names in src.dashboard
(match_odds), so a refresh that is skipped still leaves the last odds on the page.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

from src.common import PROJECT_ROOT, get_logger, load_config, project_path

log = get_logger("odds")
BOOK_NAMES = {"pinnacle": "Pinnacle", "stake": "Stake", "bet365": "bet365", "polymarket.us": "Polymarket",
              "unibet": "Unibet", "thunderpick.io": "Thunderpick", "gamdom": "Gamdom", "betmgm.co.uk": "BetMGM"}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def load_state(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ---------------- fetching ----------------
class Budget:
    """Requests used this calendar month (UTC), kept in the odds file so it survives fresh runners."""

    def __init__(self, state: dict, limit: int, now: datetime):
        month = now.strftime("%Y-%m")
        self.used = state.get("requests_used", 0) if state.get("month") == month else 0
        self.month, self.limit = month, limit

    def left(self) -> int:
        return self.limit - self.used


def find_key(data, name):
    """The first value under key `name` anywhere in a JSON response (the /account layout is not pinned down)."""
    if isinstance(data, dict):
        if name in data:
            return data[name]
        data = list(data.values())
    if isinstance(data, list):
        for v in data:
            found = find_key(v, name)
            if found is not None:
                return found
    return None


def account(cfg: dict, key: str, now: datetime) -> dict | None:
    """Plan allowance and requests used this period, from /account. Unmetered, so safe to call every run."""
    try:
        r = requests.get(cfg["odds"]["api_url"].rstrip("/") + "/account", params={"apiKey": key}, timeout=30)
        data = r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError) as e:
        log.warning("OddsPapi /account: %s", type(e).__name__)
        return None
    if data is None:
        log.warning("OddsPapi /account: HTTP %s", r.status_code)
        return None
    limit, count = find_key(data, "request_limit"), find_key(data, "request_count")
    if not isinstance(count, int):
        log.warning("OddsPapi /account: no request_count in the answer (keys: %s)", list(data)[:10])
        return None
    return {"request_limit": limit if isinstance(limit, int) else None, "request_count": count,
            "month": now.strftime("%Y-%m"), "checked_at": iso(now)}


def upcoming_soon(cfg: dict, now: datetime, hours: float | None = None) -> bool:
    """Is a Liquipedia-listed RLCS match within `hours` (default odds.only_within_hours)? (No point spending
    requests otherwise.)"""
    db = project_path(cfg["paths"]["db"])
    if not db.exists():
        return False
    until = iso(now + timedelta(hours=cfg["odds"]["only_within_hours"] if hours is None else hours))
    with closing(sqlite3.connect(db)) as conn:
        try:
            row = conn.execute("SELECT 1 FROM upcoming_matches WHERE date >= ? AND date <= ? LIMIT 1",
                               (iso(now - timedelta(hours=3)), until)).fetchone()
        except sqlite3.OperationalError:     # no such table yet
            return False
    return row is not None


def due(cfg: dict, state: dict, budget: Budget, now: datetime, force: bool) -> tuple[bool, str]:
    ocfg = cfg["odds"]
    need = 1 + len(ocfg["bookmakers"])
    if budget.left() < need:
        return False, f"monthly budget used ({budget.used}/{budget.limit} requests in {budget.month})"
    if force:
        return True, "forced"
    if state.get("fetched_at"):
        age = now - parse_time(state["fetched_at"])
        every = ocfg["refresh_hours"]
        # Bookmakers often post a match day's lines only a few hours before the first match, so a refresh that
        # found nothing still to come is retried sooner while a match is close (else odds show up too late).
        if (not any(parse_time(m["start"]) > now for m in state.get("matches") or [])
                and upcoming_soon(cfg, now, ocfg["missing_within_hours"])):
            every = ocfg["missing_refresh_hours"]
        if age < timedelta(hours=every):
            return False, f"last refresh {age.total_seconds() / 3600:.1f} h ago (every {every} h)"
    if not upcoming_soon(cfg, now):
        return False, f"no RLCS match in the next {ocfg['only_within_hours']} h"
    return True, "match coming up"


def fetch(cfg: dict, key: str, budget: Budget, now: datetime) -> list[dict] | None:
    """Upcoming Rocket League fixtures with series-winner odds per bookmaker. None if the fixture list failed."""
    ocfg = cfg["odds"]
    session = requests.Session()
    session.headers["User-Agent"] = cfg["sources"]["liquipedia"]["user_agent"]

    def get(path: str, params: dict):
        budget.used += 1                      # counted even if it fails: OddsPapi may still count it
        try:
            r = session.get(ocfg["api_url"].rstrip("/") + path, params={**params, "apiKey": key}, timeout=60)
        except requests.RequestException as e:
            log.warning("OddsPapi %s: network error %s", path, type(e).__name__)
            return None
        if r.status_code == 404:              # OddsPapi: nothing scheduled / no odds
            return []
        if r.status_code != 200:
            log.warning("OddsPapi %s: HTTP %s %s", path, r.status_code, r.text[:200].replace(key, "***"))
            return None
        return r.json()

    fixtures = get("/fixtures", {"sportId": ocfg["sport_id"], "from": iso(now),
                                 "to": (now + timedelta(days=ocfg["days_ahead"])).strftime("%Y-%m-%d")})
    if fixtures is None:
        return None
    out = {f["fixtureId"]: {"fixture_id": f["fixtureId"], "start": f["startTime"], "tournament": f.get("tournamentName"),
                            "team1": f.get("participant1Name"), "team2": f.get("participant2Name"), "odds": {}}
           for f in fixtures if f.get("statusId") == 0}
    tournaments = sorted({f["tournamentId"] for f in fixtures if f.get("hasOdds") and f["fixtureId"] in out})
    market = str(ocfg["winner_market"])
    o1, o2 = market, str(ocfg["winner_market"] + 1)     # outcome ids: participant 1, participant 2
    for book in ocfg["bookmakers"]:
        for i in range(0, len(tournaments), 5):
            if budget.left() <= 0:
                log.warning("OddsPapi: monthly budget reached mid-refresh; stopping")
                break
            rows = get("/odds-by-tournaments", {"bookmaker": book,
                                                "tournamentIds": ",".join(map(str, tournaments[i:i + 5]))})
            for row in rows or []:
                fx = out.get(row.get("fixtureId"))
                b = (row.get("bookmakerOdds") or {}).get(book) or {}
                if fx is None or b.get("suspended"):
                    continue
                outcomes = (b.get("markets", {}).get(market) or {}).get("outcomes", {})
                prices = [(outcomes.get(o) or {}).get("players", {}).get("0", {}) for o in (o1, o2)]
                if all(p.get("active") and (p.get("price") or 0) > 1 for p in prices):
                    fx["odds"][book] = {"p1": prices[0]["price"], "p2": prices[1]["price"],
                                        "changed_at": max(p.get("changedAt") or "" for p in prices)}
    return [f for f in out.values() if f["odds"]]


def save(path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")


def refresh(force: bool = False) -> None:
    cfg = load_config()
    ocfg = cfg["odds"]
    if not ocfg.get("enabled"):
        log.info("Odds: disabled in config.yaml")
        return
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("ODDSPAPI_API_KEY", "").strip()
    if not key:
        log.info("Odds: no ODDSPAPI_API_KEY; the page shows no market odds")
        return
    path = project_path(ocfg["file"])
    state, now = load_state(path), now_utc()
    budget = Budget(state, ocfg["monthly_request_budget"], now)
    acct = account(cfg, key, now)
    if acct:
        state["account"] = acct
        budget.used = max(budget.used, acct["request_count"])   # OddsPapi's own count wins
    go, why = due(cfg, state, budget, now, force)
    if not go:
        log.info("Odds: not refreshed: %s", why)
        if acct:
            save(path, state)
        return
    before = budget.used
    matches = fetch(cfg, key, budget, now)
    if acct:
        acct2 = account(cfg, key, now_utc())
        if acct2:
            state["account"] = acct2
    state.update({"month": budget.month, "requests_used": budget.used})
    if matches is not None:
        state.update({"fetched_at": iso(now), "matches": matches})
    save(path, state)
    log.info("Odds: %s fixtures with odds (%s requests; %s/%s used in %s)",
             "failed" if matches is None else len(matches), budget.used - before, budget.used, budget.limit, budget.month)


# ---------------- matching (used by the dashboard) ----------------
FILLER = {"esports", "esport", "team", "gaming", "gg", "club", "the"}


def norm_team(name: str) -> str:
    """'NRG Esports' -> 'nrg', 'Team Vitality' -> 'vitality', 'Gen.G Mobil1 Racing' -> 'geng mobil1 racing'."""
    words = re.sub(r"\(.*?\)", " ", (name or "").lower())
    words = re.sub(r"[^a-z0-9 ]", "", words.replace("&", " and ")).split()
    kept = [w for w in words if w not in FILLER]
    return " ".join(kept or words)


def same_team(a: str, b: str) -> float:
    """1.0 for the same name after normalising, a prefix ('geng' in 'geng mobil1 racing') or initials ('nip');
    else a similarity in [0, 1)."""
    na, nb = norm_team(a), norm_team(b)
    if not na or not nb:
        return 0.0
    if na == nb or na.startswith(nb + " ") or nb.startswith(na + " "):
        return 1.0
    for short, long_ in ((na, nb), (nb, na)):     # 'nip' = Ninjas in Pyjamas
        words = long_.split()
        if " " not in short and len(words) >= 2 and short == "".join(w[0] for w in words):
            return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def match_odds(upcoming: list[dict], state: dict, cfg: dict) -> dict:
    """match_id -> [{book, name, odds_a, odds_b, changed_at}] for the page, oriented to each match's team A.
    A fixture matches when it starts within odds.match_window_hours of the Liquipedia time (same day if
    Liquipedia has no time) and both teams are the same (similarity >= odds.min_name_similarity)."""
    ocfg = cfg["odds"]
    out, used = {}, set()
    for m in upcoming:
        try:
            when = parse_time(m["date"])
        except (TypeError, ValueError):
            continue
        window = timedelta(hours=ocfg["match_window_hours"] if m.get("date_has_time") else 36)
        best = None
        for f in state.get("matches", []):
            if f["fixture_id"] in used or abs(parse_time(f["start"]) - when) > window:
                continue
            straight = min(same_team(m["team_a_id"], f["team1"]), same_team(m["team_b_id"], f["team2"]))
            swapped = min(same_team(m["team_a_id"], f["team2"]), same_team(m["team_b_id"], f["team1"]))
            score, flip = max((straight, False), (swapped, True))
            if score >= ocfg["min_name_similarity"] and (best is None or score > best[0]):
                best = (score, flip, f)
        if best is None:
            continue
        _, flip, f = best
        used.add(f["fixture_id"])
        out[m["match_id"]] = [{"book": book, "name": BOOK_NAMES.get(book, book),
                               "odds_a": o["p2"] if flip else o["p1"], "odds_b": o["p1"] if flip else o["p2"],
                               "changed_at": o.get("changed_at")}
                              for book, o in f["odds"].items()]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="refresh now, whatever the schedule (within the budget)")
    refresh(parser.parse_args().force)


if __name__ == "__main__":
    main()
