"""Pull RLCS event pages from Liquipedia's MediaWiki API (wikitext only, cached).

Steps:
  1. list every page under each season prefix (e.g. "Rocket League Championship Series/2024/...")
  2. check each page's latest revision id; download wikitext only for new or changed pages
     (50 pages per request)
  3. resolve team codes used in matches (e.g. "kc") to team page names ("Karmine Corp"),
     and follow redirects on team pages to spot renamed / merged orgs

Liquipedia API terms: identify yourself in the User-Agent, max 1 request per 2s
(1 per 30s for parse/expandtemplates), and accept gzip. Content is CC-BY-SA 3.0.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from dotenv import load_dotenv

from src.common import PROJECT_ROOT, title_season, get_logger, load_config, project_path
from src.api_usage import liquipedia_counter
from src.ingest.http_client import CachedClient, RateLimiter

log = get_logger("liquipedia")
BATCH = 50  # MediaWiki max titles per query


def page_cache_name(title: str) -> str:
    """Short, Windows-safe file name for a page title."""
    return hashlib.md5(title.encode("utf-8")).hexdigest() + ".json"


def user_agent(base: str) -> str:
    """Liquipedia's API terms ask clients to give contact details. The email comes from LIQUIPEDIA_CONTACT
    (.env locally, a repository secret on GitHub Actions) so it is sent to Liquipedia but never committed."""
    load_dotenv(PROJECT_ROOT / ".env")
    contact = os.getenv("LIQUIPEDIA_CONTACT", "").strip()
    if not contact:
        return base
    return base[:-1] + f"; {contact})" if base.endswith(")") else f"{base} ({contact})"


class Liquipedia:
    def __init__(self, max_retries: int | None = None):
        """max_retries: attempts per request before giving up on HTTP 429 (default sources.liquipedia.max_retries)."""
        config = load_config()
        self.cfg = config["sources"]["liquipedia"]
        self.raw = project_path(config["paths"]["raw_dir"]) / "liquipedia"
        # Liquipedia rate-limits by IP (GitHub's runners share theirs): if it keeps refusing, stop and let
        # the run continue with cached data instead of retrying every request for ~10 minutes each.
        self.client = CachedClient(self.cfg["api_url"], {"User-Agent": user_agent(self.cfg["user_agent"]),
                                                         "Accept-Encoding": "gzip"},
                                   max_retries=max_retries or self.cfg.get("max_retries", 3),
                                   abort_on_rate_limit=True)
        count = liquipedia_counter()      # for the Liquipedia quota bar on the page (src.api_usage)
        self.limiter = RateLimiter(self.cfg["seconds_between_requests"], on_call=count)
        self.parse_limiter = RateLimiter(self.cfg["seconds_between_parse_requests"], on_call=lambda: count(parse=True))

    def _query(self, params: dict, cache_name: str, refresh: bool = True, limiter=None) -> dict | None:
        params = {**params, "format": "json", "formatversion": "2"}
        return self.client.get_json("", params, self.raw / "api" / cache_name, limiter or self.limiter,
                                    refresh=refresh, method="POST" if "text" in params else "GET")

    # ---------- 1. page lists ----------
    def list_pages(self, season: str, refresh: bool) -> list[str]:
        prefix = f"{self.cfg['series_root']}/{season}"
        titles, cont, n = [], {}, 0
        while True:
            data = self._query({"action": "query", "list": "allpages", "apprefix": prefix,
                                "apnamespace": 0, "aplimit": 500, **cont},
                               f"allpages_{season.replace('/', '_')}_{n}.json", refresh=refresh)
            if data is None:
                break
            titles += [p["title"] for p in data["query"]["allpages"]]
            if "continue" not in data:
                break
            cont, n = {"apcontinue": data["continue"]["apcontinue"]}, n + 1
        skip = self.cfg["skip_title_parts"]
        kept = [t for t in titles if not any(part in t.split("/") for part in skip)]
        log.info("Season %s: %s pages listed, %s kept after skipping %s", season, len(titles), len(kept), skip)
        return kept

    def discover_seasons(self) -> list[str]:
        """Page-path prefixes to list: the configured seasons plus any newer season Liquipedia has added,
        wherever it sits under the series root. Liquipedia moved 2027 to
        'Rocket League Championship Series/Club Championship/2027/...', so a new season can appear
        one level deeper than before; a scheduled run picks it up without editing config.yaml."""
        configured = self.cfg["seasons"]
        newest = max(configured)
        found = set()
        for title in self.list_pages("", refresh=True):
            season, _ = title_season(title)
            if season and season > newest:
                parts = title.split("/")[1:]
                found.add("/".join(parts[:parts.index(season) + 1]))     # e.g. "Club Championship/2027"
        if found:
            log.warning("New RLCS season(s) on Liquipedia: %s. Included automatically. Add the matching "
                        "ballchasing group id to sources.ballchasing.rlcs_season_groups in config.yaml "
                        "so lineups and stats are pulled too.", sorted(found))
        return list(configured) + sorted(found)

    # ---------- 2. wikitext ----------
    def fetch_pages(self, titles: list[str]) -> None:
        pages_dir = self.raw / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        to_fetch = []
        for i in range(0, len(titles), BATCH):
            chunk = titles[i:i + BATCH]
            info = self._query({"action": "query", "prop": "info", "titles": "|".join(chunk)},
                               "info_latest.json")
            for p in (info or {}).get("query", {}).get("pages", []):
                cached = pages_dir / page_cache_name(p["title"])
                if p.get("missing"):
                    continue
                if not cached.exists() or json.loads(cached.read_text(encoding="utf-8"))["revid"] != p["lastrevid"]:
                    to_fetch.append(p["title"])
        log.info("Wikitext: %s pages new or changed, %s unchanged", len(to_fetch), len(titles) - len(to_fetch))
        for i in range(0, len(to_fetch), BATCH):
            chunk = to_fetch[i:i + BATCH]
            data = self._query({"action": "query", "prop": "revisions", "rvprop": "ids|content",
                                "rvslots": "main", "titles": "|".join(chunk)}, "revisions_latest.json")
            for p in (data or {}).get("query", {}).get("pages", []):
                if "revisions" not in p:
                    continue
                rev = p["revisions"][0]
                (pages_dir / page_cache_name(p["title"])).write_text(json.dumps(
                    {"title": p["title"], "revid": rev["revid"], "wikitext": rev["slots"]["main"]["content"]}),
                    encoding="utf-8")

    # ---------- 3. team codes and redirects ----------
    def resolve_team_codes(self, codes: set[str]) -> None:
        """Expand {{Team|code}} for each code to get the team's page name. Cached in team_codes.json."""
        out_file = self.raw / "team_codes.json"
        known = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
        todo = sorted(c for c in codes if c and c.lower() not in known)
        log.info("Team codes: %s known, %s to resolve", len(known), len(todo))
        per_call = 150
        for i in range(0, len(todo), per_call):
            chunk = todo[i:i + per_call]
            text = "\n@@\n".join("{{Team|%s}}" % c for c in chunk)
            data = self._query({"action": "expandtemplates", "prop": "wikitext", "text": text},
                               "expand_latest.json", limiter=self.parse_limiter)
            if data is None:
                continue
            parts = data["expandtemplates"]["wikitext"].split("\n@@\n")
            for code, part in zip(chunk, parts):
                links = re.findall(r"\[\[([^|\]]+)(?:\|[^\]]*)?\]\]", part)
                links = [l for l in links if not l.startswith(("File:", "Category:"))]
                known[code.lower()] = links[-1] if links else None
            out_file.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
        unresolved = [c for c, v in known.items() if v is None]
        if unresolved:
            log.warning("%s team codes did not resolve, e.g. %s", len(unresolved), unresolved[:10])

    def resolve_team_redirects(self, team_pages: set[str]) -> None:
        """Record which team pages redirect elsewhere (renames/merges). Cached in team_redirects.json."""
        out_file = self.raw / "team_redirects.json"
        known = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
        todo = sorted(t for t in team_pages if t and t not in known)
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            data = self._query({"action": "query", "redirects": 1, "titles": "|".join(chunk)}, "redirects_latest.json")
            q = (data or {}).get("query", {})
            normalized = {n["from"]: n["to"] for n in q.get("normalized", [])}
            redirects = {r["from"]: r["to"] for r in q.get("redirects", [])}
            for t in chunk:
                name = normalized.get(t, t)
                known[t] = redirects.get(name, name)
        out_file.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
        moved = {k: v for k, v in known.items() if k != v}
        log.info("Team pages: %s checked, %s redirect to another page", len(known), len(moved))

    def run(self) -> None:
        from src.clean.parse_liquipedia import load_parsed_pages  # avoids a circular import

        seasons = self.discover_seasons()
        titles = []
        for season in seasons:
            titles += self.list_pages(season, refresh=True)
        self.fetch_pages(titles)
        parsed = load_parsed_pages(self.raw / "pages")
        codes = {opp["code"] for page in parsed for m in page["matches"] for opp in m["opponents"] if opp["code"]}
        self.resolve_team_codes(codes)
        team_codes = json.loads((self.raw / "team_codes.json").read_text(encoding="utf-8"))
        roster_teams = {r["team"] for page in parsed for r in page["rosters"]}
        self.resolve_team_redirects({v for v in team_codes.values() if v} | roster_teams)
        log.info("Liquipedia done: %s", self.client.stats)
