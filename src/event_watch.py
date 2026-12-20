"""Offseason watch: while Stats updates are paused, look once a day for a newly announced RLCS event.

    python -m src.event_watch          # used by .github/workflows/event-watch.yml

Liquipedia lists every RLCS page under "Rocket League Championship Series/...". This lists them (a few
requests), reads the event pages of the current and later seasons (one request per 50 pages), and keeps the
S-Tier and A-Tier events (sources.liquipedia.tiers) whose start date is still ahead. About 5-10 Liquipedia
requests a day, and none to OddsPapi or ballchasing.

It writes for the workflow (GITHUB_OUTPUT):
  announce=true  an event appeared that was not announced before: the workflow opens a GitHub issue
                 (GitHub emails it to you), with the text from outputs/new_events.md
  resume=true    a known event starts within server.resume_days_before_event days: the workflow re-enables
                 the Stats update workflow, which then picks the event up on its own
  blocked=true   Liquipedia answered HTTP 429 (it temporarily blocks IPs, and GitHub's runners share theirs):
                 nothing was checked today. The script asks once and stops, because Liquipedia warns that
                 repeated hits on a block can make it permanent; the workflow tries again the next day and
                 only fails once no check has worked for several days.
Events already announced are kept in data/event_watch.json, so each one is announced once.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone

from src.common import get_logger, load_config, project_path, title_season

log = get_logger("event_watch")
BATCH = 50
LIQUIPEDIA = "https://liquipedia.net/rocketleague/"
DATE = re.compile(r"(\d{4})-(\d{2}|\?\?)-(\d{2}|\?\?)")


def date_range(value: str | None) -> tuple[date, date] | None:
    """Earliest and latest day a Liquipedia date can mean: '2027-03-??' -> (Mar 1, Mar 31)."""
    m = DATE.match((value or "").strip())
    if not m:
        return None
    year = int(m.group(1))
    month, day = m.group(2), m.group(3)
    if month == "??":
        return date(year, 1, 1), date(year, 12, 31)
    month = int(month)
    if day == "??":
        last = (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1))
        return date(year, month, 1), last
    return (date(year, month, int(day)),) * 2


def event_root(title: str) -> str | None:
    """The top-level event a page belongs to: '.../2027/Major 1/Europe' -> '.../2027/Major 1'."""
    season, split = title_season(title)
    if not season or not split:
        return None
    parts = title.split("/")
    return "/".join(parts[:parts.index(season) + 2])


def candidate_pages(titles: list[str], today: date, skip_parts: list[str]) -> list[str]:
    """Event pages worth reading: this season or later, the event page itself or one level below it
    (regional events), without stats/rankings pages."""
    out = []
    for title in titles:
        season, _ = title_season(title)
        root = event_root(title)
        if not root or season < str(today.year) or any(p in title.split("/") for p in skip_parts):
            continue
        if title.count("/") - root.count("/") <= 1:
            out.append(title)
    return out


def upcoming_events(pages: list[tuple[str, str]], tiers: set[int], today: date) -> dict[str, dict]:
    """Top-level events with a start date still ahead, from (title, wikitext) pairs."""
    from src.clean.parse_liquipedia import first_template, strip_comments

    events: dict[str, dict] = {}
    for title, wikitext in pages:
        found = first_template(strip_comments(wikitext), "Infobox league")
        if not found:
            continue
        box = found[1]
        tier = int(box["liquipediatier"]) if (box.get("liquipediatier") or "").strip().isdigit() else None
        start = date_range(box.get("sdate"))
        if tier not in tiers or not start or start[1] < today:
            continue
        root = event_root(title)
        event = events.setdefault(root, {"title": root, "name": None, "start": None, "earliest": None,
                                         "url": LIQUIPEDIA + root.replace(" ", "_")})
        if title == root:
            event["name"] = (box.get("name") or "").strip() or None
        if event["earliest"] is None or start[0] < date.fromisoformat(event["earliest"]):
            event["earliest"], event["start"] = start[0].isoformat(), box.get("sdate").strip()
    for event in events.values():
        event["name"] = event["name"] or event["title"].split("/", 1)[1]
    return events


def fetch_upcoming(cfg: dict, today: date) -> dict[str, dict]:
    from src.ingest.liquipedia import Liquipedia

    lp = Liquipedia(max_retries=1)     # one try: retrying into an IP block only extends it
    titles = lp.list_pages("", refresh=True)
    wanted = candidate_pages(titles, today, cfg["sources"]["liquipedia"]["skip_title_parts"])
    log.info("%s RLCS pages listed, %s event pages from %s on to read", len(titles), len(wanted), today.year)
    pages = []
    for i in range(0, len(wanted), BATCH):
        data = lp._query({"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                          "titles": "|".join(wanted[i:i + BATCH])}, "event_watch.json")
        for p in (data or {}).get("query", {}).get("pages", []):
            if p.get("revisions"):
                pages.append((p["title"], p["revisions"][0]["slots"]["main"]["content"]))
    return upcoming_events(pages, set(cfg["sources"]["liquipedia"]["tiers"]), today)


def decide(events: dict[str, dict], announced: list[str], today: date, resume_days: int) -> tuple[list[dict], bool]:
    """(events to announce, whether to resume the Stats updates now)."""
    new = sorted((e for t, e in events.items() if t not in announced), key=lambda e: e["earliest"])
    resume = any(date.fromisoformat(e["earliest"]) - timedelta(days=resume_days) <= today for e in events.values())
    return new, resume


def message(new: list[dict], resume_days: int) -> tuple[str, str]:
    first = new[0]
    title = f"New RLCS event announced: {first['name']} (starts {first['start']})"
    if len(new) > 1:
        title = f"{len(new)} new RLCS events announced, first: {first['name']} (starts {first['start']})"
    lines = ["Liquipedia now lists:", ""]
    for e in new:
        lines.append(f"- [{e['name']}]({e['url']}), starts {e['start']}")
    lines += ["", f"Stats updates are paused for the offseason. They turn back on by themselves "
              f"{resume_days} days before an event starts (the Stats update workflow is re-enabled), "
              f"so the site is ready for its first matches. To start them sooner, open the Actions tab, "
              f"pick \"Stats update\" and choose \"Enable workflow\".",
              "", "Close this issue whenever you like; it is only a notification."]
    return title, "\n".join(lines)


def main():
    cfg = load_config()
    scfg = cfg["server"]
    today = datetime.now(timezone.utc).date()
    state_path = project_path(scfg["event_watch_file"])
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"announced": []}

    from src.ingest.http_client import RateLimited
    try:
        events = fetch_upcoming(cfg, today)
    except RateLimited as exc:
        log.warning("Liquipedia refused the request (HTTP 429), so nothing was checked today: %s", exc)
        write_outputs({"announce": "false", "resume": "false", "blocked": "true"})
        return
    new, resume = decide(events, state["announced"], today, scfg["resume_days_before_event"])
    for e in events.values():
        log.info("Upcoming: %s, starts %s%s", e["name"], e["start"], " (new)" if e in new else "")
    if not events:
        log.info("No upcoming RLCS event on Liquipedia yet")

    outputs = {"announce": "false", "resume": "true" if resume else "false", "blocked": "false"}
    if new:
        title, body = message(new, scfg["resume_days_before_event"])
        out = project_path("outputs/new_events.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body + "\n", encoding="utf-8")
        outputs.update(announce="true", title=title)
        state["announced"] = sorted(set(state["announced"]) | {e["title"] for e in new})
        state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    log.info("Announce: %s, resume: %s", outputs["announce"], outputs["resume"])
    write_outputs(outputs)


def write_outputs(outputs: dict[str, str]):
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in outputs.items())


if __name__ == "__main__":
    main()
