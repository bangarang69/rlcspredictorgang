"""When is a refresh worth it? Used by the GitHub Actions schedule, which wakes up every 30 minutes.

    python -m src.match_window --write   # after a run: save event dates + scheduled match times (data/match_window.json)
    python -m src.match_window --check   # before a run: should this wake-up do the full update?
    python -m src.match_window --next-wait   # after a run: minutes to wait before starting the next one

A wake-up runs the full update when an RLCS event is on (from a little before its first day to a little
after its last), when a known match starts soon, or once a day regardless (to find new events).
Otherwise it stops after a few seconds, so nights and off-weeks cost nothing and the APIs are left alone.
The check needs only the standard library and PyYAML, not the 1 GB of cached data.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone

from src.common import connect_db, get_logger, load_config, project_path

log = get_logger("match_window")


def parse(value: str) -> datetime:
    """ISO date or date-time (Liquipedia style) as an aware UTC datetime."""
    value = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(value if "T" in value else value + "T00:00:00+00:00")
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def write(cfg: dict) -> None:
    conn = connect_db()
    today = datetime.now(timezone.utc).date().isoformat()
    events = conn.execute("""SELECT event_id, start_date, end_date FROM events
                             WHERE start_date IS NOT NULL AND end_date >= ?""", (today,)).fetchall()
    matches = [r[0] for r in conn.execute("SELECT date FROM upcoming_matches WHERE date IS NOT NULL ORDER BY date")]
    conn.close()
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "events": [{"event_id": e, "start": s, "end": n} for e, s, n in events],
           "upcoming_matches": matches}
    path = project_path(cfg["server"]["match_window_file"])
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    log.info("Match window: %s current/upcoming events, %s scheduled matches", len(events), len(matches))


def should_run(cfg: dict, now: datetime) -> tuple[bool, str]:
    scfg = cfg["server"]
    if now.hour == scfg["daily_run_utc_hour"] and now.minute < 30:
        return True, "daily run"
    path = project_path(scfg["match_window_file"])
    if not path.exists():
        return True, "no match window saved yet"
    window = json.loads(path.read_text(encoding="utf-8"))
    before, after = timedelta(hours=scfg["hours_before_event"]), timedelta(hours=scfg["hours_after_event"])
    for e in window["events"]:
        start, end = parse(e["start"]), parse(e["end"]) + timedelta(days=1)   # end date is inclusive
        if start - before <= now <= end + after:
            return True, f"event on: {e['event_id']}"
    soon = timedelta(hours=scfg["hours_before_match"])
    for m in window["upcoming_matches"]:
        if now <= parse(m) <= now + soon:
            return True, f"match at {m}"
    return False, "no RLCS event or match near"


def next_wait(cfg: dict, now: datetime) -> int:
    """Minutes until the workflow should start its next run: short while an event or match is on (or will be
    within the short wait), long otherwise. The long wait is under hours_before_event, so a new event's start
    is never missed."""
    scfg = cfg["server"]
    busy = scfg["chain_wait_minutes_busy"]
    run, _ = should_run(cfg, now + timedelta(minutes=busy))
    return busy if run else scfg["chain_wait_minutes_idle"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--next-wait", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    if args.write:
        write(cfg)
        return
    if args.next_wait:
        print(next_wait(cfg, datetime.now(timezone.utc)))
        return
    run, reason = should_run(cfg, datetime.now(timezone.utc))
    log.info("Refresh %s: %s", "needed" if run else "skipped", reason)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"run={'true' if run else 'false'}\n")


if __name__ == "__main__":
    main()
