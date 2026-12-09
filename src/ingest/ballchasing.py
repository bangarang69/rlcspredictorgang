"""Pull RLCS replays from ballchasing.com.

Three steps, each cached under data/raw/ballchasing/:
  1. walk_trees()      - the RLCS Referee group tree per season (season > event > ... > series).
                         Writes tree_<season>.json listing every series group with its folder path.
  2. list_replays()    - every replay uploaded by RLCS Referee, in monthly upload windows.
                         The summary has date, map, OT, duration, goals and the 6 players.
  3. fetch_details()   - full per-player stats, one call per replay (slow: ~1000/hour on a free key).
                         Resumable: replays already on disk are skipped.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from src.common import PROJECT_ROOT, get_logger, load_config, project_path
from src.ingest.http_client import CachedClient, RateLimiter

log = get_logger("ballchasing")


class Ballchasing:
    def __init__(self):
        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("BALLCHASING_API_KEY")
        if not api_key:
            raise SystemExit("BALLCHASING_API_KEY is missing from .env")
        self.cfg = load_config()["sources"]["ballchasing"]
        self.raw = project_path(load_config()["paths"]["raw_dir"]) / "ballchasing"
        self.client = CachedClient(self.cfg["api_url"], {"Authorization": api_key},
                                   self.cfg["max_retries"], self.cfg["backoff_base_seconds"])
        gap = self.cfg["seconds_between_requests"]
        self.list_limiter = RateLimiter(gap, self.cfg["hourly_limit_list"])
        self.detail_limiter = RateLimiter(gap, self.cfg["hourly_limit_replay_detail"])

    # ---------- 1. group tree ----------
    def _children(self, group_id: str, refresh: bool) -> list[dict] | None:
        """All child groups of a group (follows pagination). None if a page could not be listed."""
        children, page, url = [], 0, "/groups"
        params = {"group": group_id, "count": 200}
        while url:
            cache = self.raw / "groups" / f"children_{group_id}_p{page}.json"
            data = self.client.get_json(url, params, cache, self.list_limiter, refresh=refresh)
            if data is None and cache.exists():
                log.warning("Could not re-list %s; using the copy on disk", group_id)
                data = json.loads(cache.read_text(encoding="utf-8"))
            if data is None:
                log.error("Could not list children of %s", group_id)
                return None
            children += data.get("list", [])
            url, params, page = data.get("next"), None, page + 1
        return children

    def walk_trees(self, refresh_latest: bool = True) -> None:
        seasons = self.cfg["rlcs_season_groups"]
        latest = list(seasons)[-1]
        for season, root_id in seasons.items():
            tree_file = self.raw / f"tree_{season}.json"
            previous = {}
            if tree_file.exists():
                previous = {n["id"]: n for n in json.loads(tree_file.read_text(encoding="utf-8"))["nodes"]}
            refresh = refresh_latest and season == latest
            nodes, series, failed = [], [], []

            def walk(group: dict, path: list[str], depth: int):
                # Only re-list a folder if its replay count changed since the last walk.
                prev = previous.get(group["id"])
                changed = prev is None or prev.get("indirect_replays") != group.get("indirect_replays")
                children = self._children(group["id"], refresh=refresh and changed)
                if children is None:
                    failed.append(group["id"])
                    return
                for child in children:
                    node = {"id": child["id"], "name": child["name"], "parent_id": group["id"],
                            "path": path + [child["name"]], "depth": depth,
                            "direct_replays": child.get("direct_replays", 0),
                            "indirect_replays": child.get("indirect_replays", 0)}
                    nodes.append(node)
                    if node["direct_replays"] > 0:
                        series.append(node)          # a series: holds the game replays directly
                    elif node["indirect_replays"] > 0:
                        walk(child, node["path"], depth + 1)

            root = {"id": root_id, "indirect_replays": None}  # always re-list the season root if refreshing
            walk(root, [], 1)
            if failed and previous:
                # A network/API failure must never replace a good tree with an empty or partial one.
                log.error("Season %s: %s folders could not be listed; keeping the previous tree (%s folders)",
                          season, len(failed), len(previous))
                continue
            tree_file.write_text(json.dumps({"season": season, "root": root_id, "nodes": nodes,
                                             "walked_at": datetime.now(timezone.utc).isoformat()}, indent=1),
                                 encoding="utf-8")
            log.info("Season %s: %s folders, %s series groups, %s replays in series",
                     season, len(nodes), len(series), sum(s["direct_replays"] for s in series))
        log.info("Tree walk done: %s", self.client.stats)

    # ---------- 2. replay summaries ----------
    def list_replays(self, start: str = "2021-09-01") -> None:
        """List RLCS Referee uploads newer than anything already on disk, as one paginated stream.

        Note: the API honours 'created-after' but ignores 'created-before', so the listing is a
        single stream sorted by upload time. Each run starts after the newest upload already cached.
        """
        lists_dir = self.raw / "replay_lists"
        newest = None
        for page_file in lists_dir.glob("since_*.json"):
            for r in json.loads(page_file.read_text(encoding="utf-8")).get("list", []):
                newest = max(newest or r["created"], r["created"])
        after = newest or f"{start}T00:00:00Z"
        tag = re.sub(r"[^0-9TZ]", "", after)[:16]
        url = "/replays"
        params = {"uploader": self.cfg["rlcs_uploader_id"], "count": 200,
                  "sort-by": "created", "sort-dir": "asc",   # the docs say upload-date; the API wants created
                  "created-after": after}
        page, total = 0, 0
        while url:
            data = self.client.get_json(url, params, lists_dir / f"since_{tag}_p{page}.json",
                                        self.list_limiter, refresh=True)
            if data is None:
                raise SystemExit(f"Failed listing replays at page {page}; see outputs/logs/pipeline.log")
            new = [r for r in data.get("list", []) if r["created"] != newest]  # 'after' is inclusive-ish
            total += len(new)
            url, params, page = data.get("next"), None, page + 1
        log.info("New uploads since %s: %s replays (%s pages)", after, total, page)

    def fill_series_gaps(self) -> None:
        """Some series hold replays uploaded by other accounts, so they are missing from the
        uploader listing. List those series groups directly (one call each)."""
        listed = defaultdict(set)
        for r in load_replay_summaries(self.raw).values():
            for g in r.get("groups", []):
                listed[g["id"]].add(r["id"])
        gaps = []
        for tree_file in self.raw.glob("tree_*.json"):
            for node in json.loads(tree_file.read_text(encoding="utf-8"))["nodes"]:
                if node["direct_replays"] > len(listed.get(node["id"], ())):
                    gaps.append(node)
        log.info("Series with replays missing from the uploader listing: %s", len(gaps))
        for i, node in enumerate(gaps, 1):
            cache = self.raw / "replay_lists" / "by_group" / f"{node['id']}.json"
            if cache.exists():
                cached = json.loads(cache.read_text(encoding="utf-8"))
                if len(cached.get("list", [])) >= node["direct_replays"]:
                    continue
            self.client.get_json("/replays", {"group": node["id"], "count": 200}, cache, self.list_limiter, refresh=True)
            if i % 100 == 0:
                log.info("Gap fill progress: %s/%s %s", i, len(gaps), self.client.stats)
        log.info("Gap fill done: %s", self.client.stats)

    # ---------- 3. full replay stats ----------
    def fetch_details(self, replay_ids: list[str], max_calls: int | None = None) -> None:
        todo = [rid for rid in replay_ids if not (self.raw / "replays" / f"{rid}.json").exists()]
        log.info("Replay details: %s on disk, %s to fetch", len(replay_ids) - len(todo), len(todo))
        for i, rid in enumerate(todo[:max_calls] if max_calls else todo, 1):
            self.client.get_json(f"/replays/{rid}", None, self.raw / "replays" / f"{rid}.json", self.detail_limiter)
            if i % 100 == 0:
                log.info("Details progress: %s/%s %s", i, len(todo), self.client.stats)
        log.info("Replay details done: %s", self.client.stats)


def load_replay_summaries(raw_dir: Path) -> dict[str, dict]:
    """All cached replay summaries (uploader stream + per-series gap fills), keyed by replay id."""
    replays = {}
    lists_dir = raw_dir / "replay_lists"
    for page_file in sorted(lists_dir.glob("since_*.json")) + sorted((lists_dir / "by_group").glob("*.json")):
        for r in json.loads(page_file.read_text(encoding="utf-8")).get("list", []):
            replays[r["id"]] = r
    return replays


def rlcs_series_replay_ids(raw_dir: Path) -> list[str]:
    """Replay ids that sit in an RLCS series group (from cached tree + listings)."""
    series_ids = set()
    for tree_file in raw_dir.glob("tree_*.json"):
        for node in json.loads(tree_file.read_text(encoding="utf-8"))["nodes"]:
            if node["direct_replays"] > 0:
                series_ids.add(node["id"])
    ids = [rid for rid, r in load_replay_summaries(raw_dir).items()
           if any(g["id"] in series_ids for g in r.get("groups", []))]
    return sorted(ids)
