"""Build data/rlcs.db from the raw cache.

    python -m src.clean.build_db

The database is fully derived from data/raw/, so it is rebuilt from scratch each run
(nothing is lost: the raw API responses stay on disk).

How the two sources fit together:
  * Liquipedia gives events, series (matches), per-game scores, forfeits and listed rosters.
  * Ballchasing gives one replay per game: who actually played, goals, map, OT, duration, stats.
  * A Liquipedia match is tied to a ballchasing series group either by the 'ballchasing=' link on
    the Liquipedia match (2024 onward) or, if there is none, by date + game scores (+ rosters to
    break ties). Anything that can't be tied cleanly is written to data_issues instead of guessed.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from src.clean.parse_liquipedia import load_parsed_pages
from src.ingest.ballchasing import load_replay_summaries
from src.common import PROJECT_ROOT, connect_db, get_logger, load_config, project_path, title_season

log = get_logger("build_db")

REGIONS = {  # Liquipedia title segment -> short region code
    "Europe": "EU", "North America": "NA", "Oceania": "OCE", "South America": "SAM",
    "Middle East and North Africa": "MENA", "Middle East & North Africa": "MENA", "Asia-Pacific": "APAC",
    "Asia-Pacific North": "APAC-N", "Asia-Pacific South": "APAC-S", "Sub-Saharan Africa": "SSA",
}


def norm(name: str | None) -> str:
    """Normalise a player/team name for matching: 'Vatira.' -> 'vatira'."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def parse_iso(value: str | None) -> datetime | None:
    """ISO text -> naive UTC datetime. '2022-01-15T12:07:49-06:00' -> 2022-01-15 18:07:49.
    Times without an offset are taken as UTC."""
    if not value:
        return None
    value = re.sub(r"(\.\d+)", "", value.replace("Z", "+00:00"))  # Python 3.9 dislikes 5-digit fractions
    dt = datetime.fromisoformat(value)
    if dt.tzinfo:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def to_utc_text(value: str | None) -> str | None:
    dt = parse_iso(value)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


class Builder:
    def __init__(self):
        self.config = load_config()
        self.raw = project_path(self.config["paths"]["raw_dir"])
        self.issues: list[tuple] = []

    def issue(self, issue_type, severity, entity, entity_id, detail):
        self.issues.append((issue_type, severity, entity, entity_id, detail))

    # ================= Liquipedia =================
    def load_liquipedia(self):
        lp = self.raw / "liquipedia"
        self.pages = load_parsed_pages(lp / "pages")
        self.team_codes = json.loads((lp / "team_codes.json").read_text(encoding="utf-8"))
        self.team_redirects = json.loads((lp / "team_redirects.json").read_text(encoding="utf-8"))
        log.info("Liquipedia: %s cached pages", len(self.pages))

    def team_from_code(self, code: str | None) -> str | None:
        if not code:
            return None
        page = self.team_codes.get(code.lower())
        if page is None:
            return None
        return self.team_redirects.get(page, page)

    def team_from_name(self, name: str) -> str:
        return self.team_redirects.get(name, name)

    def build_events(self):
        tiers = set(self.config["sources"]["liquipedia"]["tiers"])
        modes = set(self.config["build"]["modes"])
        start = self.config["date_range"]["start"]
        end = self.config["date_range"]["end"] or "9999-12-31"
        self.events = {}
        for page in self.pages:
            box = page["infobox"]
            if not box:
                continue
            tier = int(box["liquipediatier"]) if (box.get("liquipediatier") or "").isdigit() else None
            if tier not in tiers or not (start <= (box.get("edate") or box.get("sdate") or "") <= end + "Z"):
                continue
            if (box.get("mode") or "3v3") not in modes:
                continue
            parts = page["title"].split("/")
            season, split = title_season(page["title"])
            region = next((REGIONS[p] for p in parts if p in REGIONS), None)
            is_lan = (box.get("type") or "").lower() == "offline"
            prize = re.sub(r"[^0-9.]", "", box.get("prizepoolusd") or "")
            self.events[page["title"]] = {
                "event_id": page["title"], "name": box.get("name") or page["title"],
                "season": season, "split": split,
                "tier": tier, "region": region or "INTL", "mode": box.get("mode") or "3v3", "is_lan": int(is_lan),
                "is_international": int(region is None), "start_date": box.get("sdate"), "end_date": box.get("edate"),
                "prize_pool_usd": float(prize) if prize else None,
                "liquipedia_url": "https://liquipedia.net/rocketleague/" + page["title"].replace(" ", "_"),
            }
        log.info("Events kept (tiers %s, from %s): %s", sorted(tiers), start, len(self.events))

    def build_lp_matches(self):
        """Liquipedia matches belonging to kept events, with team ids resolved."""
        self.lp_matches = []
        self.upcoming = []   # scheduled matches without a result yet (for predict.py)
        upcoming_from = datetime.utcnow() - timedelta(hours=self.config["build"]["upcoming_grace_hours"])
        self.lp_rosters = defaultdict(dict)  # event_id -> team_id -> list of roster entries
        for page in self.pages:
            event_id = page["event_title"]
            if event_id not in self.events:
                continue
            for r in page["rosters"]:
                self.lp_rosters[event_id][self.team_from_name(r["team"])] = r["players"]
            for m in page["matches"]:
                codes = [o["code"] for o in m["opponents"]]
                if not all(codes):
                    continue  # TBD / empty bracket slots
                teams = [self.team_from_code(c) for c in codes]
                for code, team in zip(codes, teams):
                    if team is None:
                        self.issue("team_code_unresolved", "warning", "match", m["match_key"], f"code '{code}'")
                if not all(teams):
                    continue
                if not m["games"] and not m["is_forfeit"]:
                    # Scheduled, both teams known, and not in the past (Liquipedia leaves some old
                    # qualifier matches without a result forever).
                    if not m["finished"] and m["date"]["utc"] and parse_iso(m["date"]["utc"]) >= upcoming_from:
                        self.upcoming.append(dict(m, event_id=event_id, team_ids=teams))
                    continue
                m = dict(m, event_id=event_id, team_ids=teams)
                self.lp_matches.append(m)
        log.info("Liquipedia matches with results: %s (%s forfeits)", len(self.lp_matches),
                 sum(m["is_forfeit"] for m in self.lp_matches))

    # ================= Ballchasing =================
    def load_ballchasing(self):
        bc = self.raw / "ballchasing"
        self.series = {}   # series group id -> node (with path, season)
        self.parent_of = {}
        for tree_file in bc.glob("tree_*.json"):
            tree = json.loads(tree_file.read_text(encoding="utf-8"))
            for node in tree["nodes"]:
                self.parent_of[node["id"]] = node["parent_id"]
                if node["direct_replays"] > 0:
                    self.series[node["id"]] = dict(node, season=tree["season"])
        replays = load_replay_summaries(bc)
        self.series_replays = defaultdict(list)
        for r in replays.values():
            for g in r.get("groups", []):
                if g["id"] in self.series:
                    self.series_replays[g["id"]].append(r)
                    break
        for gid, rs in self.series_replays.items():
            # The same game uploaded twice has the same Rocket League match id: keep one.
            unique = {}
            for r in rs:
                unique.setdefault(r.get("rocket_league_id") or r["id"], r)
            if len(unique) < len(rs):
                self.issue("duplicate_replay", "info", "match", gid, f"{len(rs) - len(unique)} duplicate upload(s) dropped")
            rs[:] = sorted(unique.values(), key=lambda r: parse_iso(r["date"]))
        # Drop 1v1 / 2v2 series: a 3v3 series has 3+ players on both sides in most of its replays.
        small = [g for g, rs in self.series_replays.items()
                 if sum(min(len(self.side_players(r, "blue")), len(self.side_players(r, "orange"))) >= 3 for r in rs) < len(rs) / 2]
        for g in small:
            del self.series_replays[g]
        log.info("Dropped %s ballchasing series that are not 3v3", len(small))
        self._split_multi_series_folders()
        self._merge_multi_part_games()
        self.details_dir = bc / "replays"
        log.info("Ballchasing: %s series groups, %s with listed replays, %s replays",
                 len(self.series), len(self.series_replays), sum(len(v) for v in self.series_replays.values()))

    def _split_multi_series_folders(self):
        """A few ballchasing folders hold a whole round (several series). Split them by team pairing:
        replays are grouped by the two team names, and groups that share 3+ players are merged back
        (that is the same series with a renamed team)."""
        n_split = 0
        for gid in list(self.series_replays):
            rs = self.series_replays[gid]
            clusters = []  # each: {"players": set, "replays": list}
            by_names = defaultdict(list)
            for r in rs:
                by_names[frozenset((norm(r["blue"].get("name")), norm(r["orange"].get("name"))))].append(r)
            for group in by_names.values():
                players = {self.player_id(p) for r in group for c in ("blue", "orange") for p in self.side_players(r, c)}
                home = next((c for c in clusters if len(c["players"] & players) >= 3), None)
                if home:
                    home["players"] |= players
                    home["replays"] += group
                else:
                    clusters.append({"players": players, "replays": list(group)})
            # Same two teams twice in one folder (e.g. upper then lower bracket): split on long gaps.
            gap = timedelta(hours=self.config["build"]["series_gap_hours"])
            split_clusters = []
            for c in clusters:
                chunk, last = [], None
                for r in sorted(c["replays"], key=lambda r: parse_iso(r["date"])):
                    t = parse_iso(r["date"])
                    if last is not None and t - last > gap:
                        split_clusters.append({"players": c["players"], "replays": chunk}); chunk = []
                    chunk.append(r); last = t
                split_clusters.append({"players": c["players"], "replays": chunk})
            clusters = split_clusters
            if len(clusters) < 2:
                continue
            n_split += 1
            del self.series_replays[gid]
            for k, c in enumerate(clusters, 1):
                sub = f"{gid}~{k}"
                self.series[sub] = dict(self.series[gid], id=sub)
                self.parent_of[sub] = self.parent_of.get(gid)
                self.series_replays[sub] = sorted(c["replays"], key=lambda r: parse_iso(r["date"]))
        log.info("Split %s ballchasing folders that held more than one series", n_split)

    def _merge_multi_part_games(self):
        """One game can be split over several replays after a crash/remake ('G5 A' + 'G5 B',
        'G3 [PART 1]' ... '[PART 3]'). Merge them: goals summed, the longest part supplies lineups.
        Parts are found by the game number in the title, or (titles without one) a short 0-0 replay
        followed by another replay of the same players."""
        merged_count = 0
        for gid, rs in self.series_replays.items():
            groups, loose = defaultdict(list), []
            for r in rs:
                # Last 'G<n>' in the title is the game number ('G2 vs BDS G3' -> 3; G2 is a team).
                found = re.findall(r"\bG(\d{1,2})\b", r.get("replay_title") or "")
                (groups[found[-1]] if found else loose).append(r)
            # Only a real split if every part except the longest is short (partials run ~1 minute).
            max_part = self.config["build"]["max_partial_replay_seconds"]
            parts = [g for g in groups.values() if len(g) > 1 and
                     sorted((r.get("duration") or 0) for r in g)[-2] < max_part]
            # Untitled partials: a <2 min 0-0 replay is the start of the next replay's game.
            loose.sort(key=lambda r: parse_iso(r["date"]))
            i = 0
            while i < len(loose) - 1:
                r = loose[i]
                if (r.get("duration") or 0) < max_part and self.replay_goals(r) == (0, 0):
                    parts.append([r, loose[i + 1]]); i += 2
                else:
                    i += 1
            if not parts:
                continue
            drop = set()
            for group in parts:
                group = sorted(group, key=lambda r: parse_iso(r["date"]))
                main = max(group, key=lambda r: r.get("duration") or 0)
                combined = dict(main, blue=dict(main["blue"]), orange=dict(main["orange"]))
                for color in ("blue", "orange"):
                    # Sides can swap colours between parts; count goals by the main part's players.
                    ids = {self.player_id(p) for p in self.side_players(main, color)}
                    total = 0
                    for r in group:
                        same = max(("blue", "orange"),
                                   key=lambda c: len(ids & {self.player_id(p) for p in self.side_players(r, c)}))
                        total += r[same].get("goals", 0)
                    combined[color]["goals"] = total
                combined["duration"] = sum(r.get("duration") or 0 for r in group)
                combined["overtime"] = any(r.get("overtime") for r in group)
                combined["date"] = group[0]["date"]
                combined["merged_from"] = [r["id"] for r in group]
                drop |= {r["id"] for r in group}
                rs.append(combined)
                merged_count += 1
                self.issue("multi_part_game", "info", "game", main["id"],
                           f"merged {len(group)} replays: {[r.get('replay_title') for r in group]}")
            rs[:] = sorted([r for r in rs if r["id"] not in drop or "merged_from" in r],
                           key=lambda r: parse_iso(r["date"]))
        log.info("Merged %s games that were split over several replays", merged_count)

    @staticmethod
    def replay_goals(r: dict) -> tuple[int, int]:
        return r["blue"].get("goals", 0), r["orange"].get("goals", 0)

    @staticmethod
    def side_players(r: dict, color: str) -> list[dict]:
        return r[color].get("players", [])

    @staticmethod
    def player_id(p: dict) -> str:
        pid = p.get("id") or {}
        if pid.get("platform") and pid.get("id"):
            return f"{pid['platform']}:{pid['id']}"
        return "name:" + norm(p.get("name"))

    # ================= linking =================
    def link_series(self):
        """Tie each Liquipedia match to a ballchasing series group."""
        self.links = {}  # lp match_key -> (series_id, method)
        used = set()
        claims = defaultdict(list)  # ballchasing group -> Liquipedia matches that link to it
        for m in self.lp_matches:
            gid = m["ballchasing_group"]
            if gid and gid in self.series_replays:
                claims[gid].append(m)
            elif gid:
                self.issue("bc_link_not_found", "warning", "match", m["match_key"],
                           f"Liquipedia links ballchasing group '{gid}' but no RLCS Referee replays were found in it")
        for gid, ms in claims.items():
            if len(ms) > 1:
                # Copy-paste slip on Liquipedia: keep only the match whose game scores fit the replays.
                fits = [m for m in ms if self._score_signature(m) == self._replay_signature(gid)]
                self.issue("duplicate_bc_link", "warning", "match", gid,
                           f"{len(ms)} Liquipedia matches link this group; kept {[m['match_key'] for m in fits[:1]]}")
                ms = fits[:1] if len(fits) == 1 else []
            for m in ms:
                # Liquipedia links are hand-entered; accept one only if the teams or the exact scores fit.
                if not (self._teams_fit(m, gid) or self._score_signature(m) == self._replay_signature(gid)):
                    self.issue("liquipedia_link_rejected", "warning", "match", m["match_key"],
                               f"links ballchasing group '{gid}' but neither teams nor scores match; ignored")
                    continue
                self.links[m["match_key"]] = (gid, "liquipedia_link")
                used.add(gid)

        # Index unlinked series by day for the score+date fallback.
        by_day = defaultdict(list)
        for gid, rs in self.series_replays.items():
            if gid in used:
                continue
            day = parse_iso(rs[0]["date"]).date()
            by_day[day].append(gid)

        window = self.config["build"]["link_window_days"]
        for m in self.lp_matches:
            if m["match_key"] in self.links or not m["games"] or not m["date"]["utc"]:
                continue
            day = parse_iso(m["date"]["utc"]).date()
            target = self._score_signature(m)
            candidates = []
            for offset in range(-window, window + 1):
                for gid in by_day.get(day + timedelta(days=offset), []):
                    if gid not in used and self._replay_signature(gid) == target:
                        candidates.append(gid)
            if len(candidates) > 1:
                candidates = self._best_by_roster(m, candidates)
            if len(candidates) == 1:
                self.links[m["match_key"]] = (candidates[0], "score_and_date")
                used.add(candidates[0])
            elif len(candidates) > 1:
                self.issue("ambiguous_series_link", "warning", "match", m["match_key"],
                           f"{len(candidates)} ballchasing series fit by date+score: {candidates[:5]}")
        # Second pass: same two teams within the date window, scores compatible (one list of game
        # scores contains the other, so a missing replay or an unfinished Liquipedia entry is fine).
        for m in self.lp_matches:
            if m["match_key"] in self.links or not m["date"]["utc"] or m["is_forfeit"]:
                continue
            day = parse_iso(m["date"]["utc"]).date()
            lp_sig = Counter(self._score_signature(m))
            candidates = []
            for offset in range(-window, window + 1):
                for gid in by_day.get(day + timedelta(days=offset), []):
                    if gid in used or not self._teams_fit(m, gid):
                        continue
                    bc_sig = Counter(self._replay_signature(gid))
                    if not (bc_sig - lp_sig) or not (lp_sig - bc_sig):
                        candidates.append((abs(offset), gid))
            if not candidates:
                continue
            best = min(c[0] for c in candidates)
            closest = [g for off, g in candidates if off == best]
            if len(closest) == 1:
                self.links[m["match_key"]] = (closest[0], "teams_and_date")
                used.add(closest[0])
            else:
                self.issue("ambiguous_series_link", "warning", "match", m["match_key"],
                           f"{len(closest)} ballchasing series fit by teams+date: {closest[:5]}")
        self.unlinked_series = [g for g in self.series_replays if g not in used]
        log.info("Linked %s of %s Liquipedia matches with games to replays; %s ballchasing series unlinked",
                 len(self.links), sum(1 for m in self.lp_matches if m["games"]), len(self.unlinked_series))

    @staticmethod
    def _score_signature(m: dict) -> list:
        """Game scores of a Liquipedia match, ignoring which team is which: [(1, 3), (2, 4), ...]."""
        return sorted(tuple(sorted((g["score1"], g["score2"]))) for g in m["games"])

    def _replay_signature(self, gid: str) -> list:
        return sorted(tuple(sorted(self.replay_goals(r))) for r in self.series_replays[gid])

    def _side_is_team(self, m: dict, idx: int, replay: dict, color: str) -> bool:
        """Does this replay side look like Liquipedia opponent idx? By name, or by 2+ roster players."""
        bc_name = norm(replay[color].get("name"))
        for lp_name in (norm(m["opponents"][idx]["code"]), norm(m["team_ids"][idx])):
            if lp_name and bc_name and (lp_name == bc_name or
                                        (min(len(lp_name), len(bc_name)) >= 3 and (lp_name in bc_name or bc_name in lp_name))):
                return True
        roster = self._roster_names(m["event_id"], m["team_ids"][idx])
        return len(roster & {norm(p.get("name")) for p in self.side_players(replay, color)}) >= 2

    def _teams_fit(self, m: dict, gid: str) -> bool:
        r = self.series_replays[gid][0]
        return ((self._side_is_team(m, 0, r, "blue") and self._side_is_team(m, 1, r, "orange")) or
                (self._side_is_team(m, 0, r, "orange") and self._side_is_team(m, 1, r, "blue")))

    def _roster_names(self, event_id: str, team_id: str) -> set[str]:
        return {norm(p["name"]) for p in self.lp_rosters.get(event_id, {}).get(team_id, [])}

    def _best_by_roster(self, m: dict, candidates: list[str]) -> list[str]:
        names = self._roster_names(m["event_id"], m["team_ids"][0]) | self._roster_names(m["event_id"], m["team_ids"][1])
        scored = []
        for gid in candidates:
            r = self.series_replays[gid][0]
            bc_names = {norm(p.get("name")) for c in ("blue", "orange") for p in self.side_players(r, c)}
            scored.append((len(names & bc_names), gid))
        best = max(s for s, _ in scored)
        return [g for s, g in scored if s == best and best >= 3]

    def orient(self, m: dict, replays: list[dict]) -> list[str | None]:
        """For each replay, which colour is Liquipedia's team A ('blue'/'orange'), or None if unclear.

        1) Games whose score matches Liquipedia's game at the same position (either way round) vote.
        2) Team A's core players = the players most often on the A side in those votes.
        3) Every replay is then oriented by which side holds more of team A's core players.
        Falls back to Liquipedia's listed roster for team A if no scores line up.
        """
        lp_games = m["games"]
        votes = []
        for i, r in enumerate(replays):
            bg, og = self.replay_goals(r)
            if i < len(lp_games):
                s1, s2 = lp_games[i]["score1"], lp_games[i]["score2"]
                votes.append("blue" if (bg, og) == (s1, s2) else "orange" if (bg, og) == (s2, s1) else None)
            else:
                votes.append(None)
        a_counts = Counter()
        for r, v in zip(replays, votes):
            if v:
                a_counts.update(self.player_id(p) for p in self.side_players(r, v))
        core_a = {pid for pid, _ in a_counts.most_common(3)}
        core_names = set() if core_a else self._roster_names(m["event_id"], m["team_ids"][0])
        result = []
        for r, v in zip(replays, votes):
            if core_a:
                ob = len(core_a & {self.player_id(p) for p in self.side_players(r, "blue")})
                oo = len(core_a & {self.player_id(p) for p in self.side_players(r, "orange")})
            else:
                ob = len(core_names & {norm(p.get("name")) for p in self.side_players(r, "blue")})
                oo = len(core_names & {norm(p.get("name")) for p in self.side_players(r, "orange")})
            result.append("blue" if ob > oo else "orange" if oo > ob else v)
        return result

    # ================= assemble tables =================
    def assemble(self):
        self.matches, self.games, self.rosters, self.game_players = [], [], [], []
        self.player_seen = defaultdict(list)    # player_id -> [(date, name, event_id)]
        self.bc_team_names = defaultdict(Counter)  # normalised ballchasing team name -> Counter(team_id)
        series_event = {}  # series id -> event id (to place unlinked siblings)

        for m in self.lp_matches:
            ta, tb = m["team_ids"]
            link = self.links.get(m["match_key"])
            match_id = "lp:" + m["match_key"]
            replays = self.series_replays.get(link[0], []) if link else []
            games = self._games_for_match(m, match_id, ta, tb, replays) if not m["is_forfeit"] else []
            ga = sum(1 for g in games if g["team_a_goals"] > g["team_b_goals"])
            gb = sum(1 for g in games if g["team_b_goals"] > g["team_a_goals"])
            if m["is_forfeit"]:
                s = [x.upper() for x in m["forfeit_scores"]]
                winner = ta if s[0] == "W" or s[1] in ("FF", "DQ", "L") else tb
            else:
                if m["series_score"][0] is not None and (ga, gb) != tuple(m["series_score"]):
                    self.issue("series_score_mismatch", "warning", "match", match_id,
                               f"Liquipedia says {m['series_score']}, games add up to {[ga, gb]}")
                    ga, gb = m["series_score"]
                winner = ta if ga > gb else tb if gb > ga else None
            best_of = m["bestof"] or (2 * max(ga, gb) - 1 if max(ga, gb) > 0 else None)
            game_dates = [g["date"] for g in games if g["date"]]
            date = m["date"]["utc"] or (min(game_dates) if game_dates else None)
            if not date:
                self.issue("match_without_date", "warning", "match", match_id, "no date on Liquipedia or replays")
            if link:
                series_event[link[0]] = m["event_id"]
            self.matches.append({
                "match_id": match_id, "event_id": m["event_id"], "stage": m["stage"], "round": m["container_title"],
                "date": date, "date_has_time": int(m["date"]["has_time"]), "team_a_id": ta, "team_b_id": tb,
                "best_of": best_of, "games_a": ga, "games_b": gb, "winner_id": winner,
                "is_forfeit": int(m["is_forfeit"]), "set_number": m["set_number"], "liquipedia_key": m["match_key"],
                "bc_group_id": link[0] if link else None, "has_replays": int(bool(replays)),
                "link_method": link[1] if link else "none"})
            self.games.extend(games)

        self._assemble_unlinked_series(series_event)
        self._mark_subs()
        log.info("Assembled %s matches, %s games, %s roster rows, %s player-game rows",
                 len(self.matches), len(self.games), len(self.rosters), len(self.game_players))

    def _mark_subs(self):
        """has_sub = 1 when someone outside the team's core trio for that event played.
        Core trio = the 3 players with the most games for that team at that event (from the replays,
        because in-game names often differ from Liquipedia names)."""
        event_of_match = {m["match_id"]: m["event_id"] for m in self.matches}
        event_of_game = {g["game_id"]: event_of_match[g["match_id"]] for g in self.games}
        counts = defaultdict(Counter)
        for r in self.rosters:
            ids = [r["player1_id"], r["player2_id"], r["player3_id"]]
            counts[(event_of_game[r["game_id"]], r["team_id"])].update(i for i in ids if i)
        for r in self.rosters:
            core = {pid for pid, _ in counts[(event_of_game[r["game_id"]], r["team_id"])].most_common(3)}
            ids = {r["player1_id"], r["player2_id"], r["player3_id"]} - {None}
            r["has_sub"] = int(bool(ids - core) or r["n_players"] > 3)

    def _games_for_match(self, m, match_id, ta, tb, replays):
        games = []
        colors = self.orient(m, replays) if replays else []
        used_lp = set()
        unoriented = unmatched_replays = 0
        for r, a_color in zip(replays, colors):
            if a_color is None:
                unoriented += 1
                continue
            b_color = "orange" if a_color == "blue" else "blue"
            goals = {"blue": self.replay_goals(r)[0], "orange": self.replay_goals(r)[1]}
            a_goals, b_goals = goals[a_color], goals[b_color]
            # Which Liquipedia game is this? First unused one with the same score.
            lp_game = next((g for g in m["games"] if g["game_number"] not in used_lp
                            and (g["score1"], g["score2"]) == (a_goals, b_goals)), None)
            if lp_game:
                used_lp.add(lp_game["game_number"])
                if lp_game["map"] and norm(lp_game["map"]) != norm(r.get("map_name")):
                    self.issue("map_mismatch", "info", "game", r["id"],
                               f"Liquipedia '{lp_game['map']}' vs replay '{r.get('map_name')}' (replay used)")
            else:
                unmatched_replays += 1
                self.issue("replay_not_in_liquipedia", "warning", "game", r["id"],
                           f"{match_id}: replay score {a_goals}-{b_goals} not among Liquipedia games (replay used)")
            game = {"game_id": r["id"], "match_id": match_id, "game_number": None,
                    "date": to_utc_text(r["date"]), "team_a_goals": a_goals, "team_b_goals": b_goals,
                    "overtime": int(bool(r.get("overtime"))), "duration_seconds": r.get("duration"),
                    "map": r.get("map_name"), "source": "ballchasing", "team_a_color": a_color,
                    "has_player_stats": 0}
            game["has_player_stats"] = self._add_lineups(game, r, {a_color: ("a", ta), b_color: ("b", tb)}, m["event_id"])
            for c, team in ((a_color, ta), (b_color, tb)):
                name = norm(r[c].get("name"))
                if name:
                    self.bc_team_names[name][team] += 1
            games.append(game)
        if unoriented:
            self.issue("orientation_unknown", "warning", "match", match_id,
                       f"{unoriented} replay(s) skipped: could not tell which side was {ta}")
        # Liquipedia games with no replay: keep the result, without lineups. But a replay whose score
        # disagreed with Liquipedia is the same game, so it uses up one of the unmatched Liquipedia games.
        leftover = [g for g in m["games"] if g["game_number"] not in used_lp][unmatched_replays:]
        for g in leftover:
            games.append({"game_id": f"{match_id}#g{g['game_number']}", "match_id": match_id,
                          "game_number": None, "date": m["date"]["utc"], "team_a_goals": g["score1"],
                          "team_b_goals": g["score2"], "overtime": int(g["overtime"]), "duration_seconds": None,
                          "map": g["map"], "source": "liquipedia", "team_a_color": None, "has_player_stats": 0,
                          "_order": g["game_number"]})
        # Game numbers: replay order by date; Liquipedia-only games slot in by their Liquipedia position.
        bc_games = sorted([g for g in games if g["source"] == "ballchasing"], key=lambda g: g["date"] or "")
        lp_only = [g for g in games if g["source"] == "liquipedia"]
        ordered = bc_games[:]
        for g in sorted(lp_only, key=lambda g: g["_order"]):
            ordered.insert(min(g["_order"] - 1, len(ordered)), g)
        for n, g in enumerate(ordered, 1):
            g["game_number"] = n
            g.pop("_order", None)
        if lp_only and replays:
            self.issue("missing_replays", "info", "match", match_id,
                       f"{len(lp_only)} of {len(m['games'])} games have no replay (result kept, no lineup)")
        return ordered

    def _add_lineups(self, game: dict, r: dict, sides: dict, event_id: str | None) -> int:
        """Write rosters + game_players rows for one replay. Returns 1 if full stats were available."""
        detail = None
        detail_file = self.details_dir / f"{r['id']}.json"
        if detail_file.exists():
            detail = json.loads(detail_file.read_text(encoding="utf-8"))
        seen_in_game = set()
        for color, (side, team_id) in sides.items():
            detail_players = {self.player_id(p): p for p in (detail or {}).get(color, {}).get("players", [])}
            # One entry per account: a disconnect/reconnect can list the same player twice.
            merged = {}
            for p in self.side_players(r, color):
                pid = self.player_id(p)
                if pid in seen_in_game and pid not in merged:
                    self.issue("player_on_both_sides", "warning", "game", game["game_id"], pid)
                    continue
                if pid in merged:
                    first = merged[pid]
                    first["start_time"] = min(first.get("start_time") or 0, p.get("start_time") or 0)
                    first["end_time"] = max(first.get("end_time") or 0, p.get("end_time") or 0)
                else:
                    merged[pid] = dict(p)
            seen_in_game |= set(merged)
            # Longest time on the field first, so the 3 main players come first.
            players = sorted(merged.values(), key=lambda p: -((p.get("end_time") or 0) - (p.get("start_time") or 0)))
            ids = [self.player_id(p) for p in players]
            main3 = sorted(ids[:3])
            self.rosters.append({"game_id": game["game_id"], "team_id": team_id, "side": side,
                                 "player1_id": main3[0] if len(main3) > 0 else None,
                                 "player2_id": main3[1] if len(main3) > 1 else None,
                                 "player3_id": main3[2] if len(main3) > 2 else None,
                                 "roster_key": "|".join(main3), "n_players": len(players), "has_sub": None,
                                 "lineup_source": "replay"})
            if len(players) < 3:
                self.issue("short_lineup", "warning", "game", game["game_id"], f"side {side} has {len(players)} players")
            for p, pid in zip(players, ids):
                self.player_seen[pid].append((game["date"], p.get("name"), event_id, team_id))
                st = (detail_players.get(pid) or {}).get("stats", {})
                core, boost, move, pos, demo = (st.get(k, {}) for k in ("core", "boost", "movement", "positioning", "demo"))
                self.game_players.append({
                    "game_id": game["game_id"], "player_id": pid, "team_id": team_id, "side": side,
                    "play_seconds": round((p.get("end_time") or 0) - (p.get("start_time") or 0), 1),
                    "score": p.get("score"), "mvp": int(bool(p.get("mvp"))),
                    "goals": core.get("goals"), "assists": core.get("assists"), "saves": core.get("saves"),
                    "shots": core.get("shots"), "demos_inflicted": demo.get("inflicted"), "demos_taken": demo.get("taken"),
                    "boost_bpm": boost.get("bpm"), "boost_avg_amount": boost.get("avg_amount"),
                    "boost_collected": boost.get("amount_collected"), "boost_stolen": boost.get("amount_stolen"),
                    "pct_zero_boost": boost.get("percent_zero_boost"), "pct_full_boost": boost.get("percent_full_boost"),
                    "avg_speed": move.get("avg_speed"), "pct_supersonic": move.get("percent_supersonic_speed"),
                    "avg_distance_to_ball": pos.get("avg_distance_to_ball"),
                    "pct_defensive_third": pos.get("percent_defensive_third"),
                    "pct_offensive_third": pos.get("percent_offensive_third"),
                    "pct_behind_ball": pos.get("percent_behind_ball")})
        return int(detail is not None)

    def _assemble_unlinked_series(self, series_event: dict):
        """Ballchasing series with no Liquipedia match. Kept (flagged) if their event can be inferred."""
        siblings = defaultdict(Counter)
        for gid, event_id in series_event.items():
            siblings[self.parent_of.get(gid)][event_id] += 1
        start = self.config["date_range"]["start"]
        kept = dropped = 0
        for gid in self.unlinked_series:
            replays = self.series_replays[gid]
            node = self.series[gid]
            if replays[0]["date"][:10] < start:
                continue
            ev = siblings.get(node["parent_id"])
            if not ev:
                dropped += 1
                self.issue("series_without_event", "info", "match", gid,
                           f"ballchasing series '{' > '.join(node['path'])}' not linked to any kept Liquipedia event; skipped")
                continue
            event_id = ev.most_common(1)[0][0]
            r0 = replays[0]
            teams = []
            for c in ("blue", "orange"):
                counts = self.bc_team_names.get(norm(r0[c].get("name")))
                teams.append(counts.most_common(1)[0][0] if counts else "bc:" + (r0[c].get("name") or "unknown"))
            if any(t.startswith("bc:") for t in teams):
                self.issue("team_from_ballchasing_name", "warning", "match", "bc:" + gid,
                           f"no Liquipedia team for ballchasing name(s) {[r0['blue'].get('name'), r0['orange'].get('name')]}")
            match_id = "bc:" + gid
            # Orient every replay by player overlap with the first replay's blue side.
            core_a = {self.player_id(p) for p in self.side_players(r0, "blue")}
            games = []
            for n, r in enumerate(replays, 1):
                ob = len(core_a & {self.player_id(p) for p in self.side_players(r, "blue")})
                oo = len(core_a & {self.player_id(p) for p in self.side_players(r, "orange")})
                a_color = "blue" if ob >= oo else "orange"
                b_color = "orange" if a_color == "blue" else "blue"
                goals = {"blue": self.replay_goals(r)[0], "orange": self.replay_goals(r)[1]}
                game = {"game_id": r["id"], "match_id": match_id, "game_number": n, "date": to_utc_text(r["date"]),
                        "team_a_goals": goals[a_color], "team_b_goals": goals[b_color],
                        "overtime": int(bool(r.get("overtime"))), "duration_seconds": r.get("duration"),
                        "map": r.get("map_name"), "source": "ballchasing", "team_a_color": a_color, "has_player_stats": 0}
                game["has_player_stats"] = self._add_lineups(game, r, {a_color: ("a", teams[0]), b_color: ("b", teams[1])}, event_id)
                games.append(game)
            ga = sum(1 for g in games if g["team_a_goals"] > g["team_b_goals"])
            gb = len(games) - ga
            self.matches.append({
                "match_id": match_id, "event_id": event_id, "stage": " > ".join(node["path"][:-1]), "round": None,
                "date": games[0]["date"], "date_has_time": 1, "team_a_id": teams[0], "team_b_id": teams[1],
                "best_of": None, "games_a": ga, "games_b": gb, "winner_id": teams[0] if ga > gb else teams[1],
                "is_forfeit": 0, "set_number": None, "liquipedia_key": None, "bc_group_id": gid, "has_replays": 1,
                "link_method": "ballchasing_only"})
            self.issue("ballchasing_only_series", "info", "match", match_id,
                       f"'{node['name']}' ({len(games)} games) has replays but no matching Liquipedia match; best_of unknown")
            self.games.extend(games)
            kept += 1
        log.info("Unlinked ballchasing series: %s kept as ballchasing-only, %s skipped (no event)", kept, dropped)

    # ================= teams and players =================
    def build_teams_players(self):
        team_dates = defaultdict(list)
        team_regions = defaultdict(Counter)
        for m in self.matches:
            for t in (m["team_a_id"], m["team_b_id"]):
                team_dates[t]  # every team in a match gets a row, even if the match has no date
                if m["date"]:
                    team_dates[t].append(m["date"])
                ev = self.events.get(m["event_id"])
                if ev and not ev["is_international"]:
                    team_regions[t][ev["region"]] += 1
        self.teams = [{"team_id": t, "name": t[3:] if t.startswith("bc:") else t,
                       "region": team_regions[t].most_common(1)[0][0] if team_regions[t] else None,
                       "first_seen": min(d) if d else None, "last_seen": max(d) if d else None}
                      for t, d in team_dates.items()]
        self.team_aliases = []
        used_teams = set(team_dates)
        for code, page in self.team_codes.items():
            if page and self.team_redirects.get(page, page) in used_teams:
                self.team_aliases.append({"alias": code, "alias_type": "liquipedia_code",
                                          "team_id": self.team_redirects.get(page, page), "note": None})
        for page, target in self.team_redirects.items():
            if page != target and target in used_teams:
                self.team_aliases.append({"alias": page, "alias_type": "liquipedia_page", "team_id": target,
                                          "note": "Liquipedia redirects this page: renamed or merged org, please review"})
                self.issue("team_page_redirect", "info", "team", page, f"Liquipedia redirects '{page}' -> '{target}'")
        for name, counts in self.bc_team_names.items():
            team, n = counts.most_common(1)[0]
            note = None
            if len(counts) > 1:
                note = f"also used for {dict(list(counts.items())[:5])}"
                self.issue("ambiguous_bc_team_name", "info", "team", name, note)
            self.team_aliases.append({"alias": name, "alias_type": "ballchasing_name", "team_id": team, "note": note})

        # Players: latest name, liquipedia name via roster name match, latest regional event region.
        lp_name_lookup = defaultdict(dict)  # event -> team -> norm name -> roster name
        for ev, teams in self.lp_rosters.items():
            for team, plist in teams.items():
                for p in plist:
                    lp_name_lookup[ev].setdefault(team, {})[norm(p["name"])] = p["link"]
        self.players, self.player_aliases = [], []
        for pid, seen in self.player_seen.items():
            seen.sort(key=lambda s: s[0] or "")
            lp_names = Counter()
            region = None
            names = defaultdict(list)
            for date, name, ev, team in seen:
                names[name].append(date)
                lp = lp_name_lookup.get(ev, {}).get(team, {}).get(norm(name))
                if lp:
                    lp_names[lp] += 1
                e = self.events.get(ev)
                if e and not e["is_international"]:
                    region = e["region"]
            for name, dates in names.items():
                self.player_aliases.append({"player_id": pid, "name": name, "first_seen": min(d for d in dates if d) if any(dates) else None,
                                            "last_seen": max(d for d in dates if d) if any(dates) else None})
            if len(lp_names) > 1:
                self.issue("ambiguous_player_name", "info", "player", pid, f"matches several Liquipedia names: {dict(lp_names)}")
            self.players.append({"player_id": pid, "name": seen[-1][1],
                                 "liquipedia_name": lp_names.most_common(1)[0][0] if lp_names else None,
                                 "region": region, "country": None,
                                 "first_seen": seen[0][0], "last_seen": seen[-1][0]})

    # ================= listed rosters for games without a replay =================
    def fill_listed_rosters(self):
        """Each team's listed starting 3 per event (Liquipedia) -> table listed_lineups.
        Games with a result but no replay use it, flagged lineup_source = 'liquipedia_roster'.
        Players never seen in a replay get an id 'lp:<Liquipedia page>' so they keep one identity."""
        games_seen = {p["player_id"]: len(self.player_seen[p["player_id"]]) for p in self.players}
        link_to_pid = {}
        for p in sorted(self.players, key=lambda p: games_seen[p["player_id"]]):
            if p["liquipedia_name"]:
                link_to_pid[p["liquipedia_name"]] = p["player_id"]   # most-used account wins
        team_usage = defaultdict(Counter)   # team -> Counter(player_id) from replays, to pick starters
        for r in self.rosters:
            team_usage[r["team_id"]].update(i for i in (r["player1_id"], r["player2_id"], r["player3_id"]) if i)

        # 1. The listed starting 3 for every (event, team).
        lineup, new_players = {}, {}
        for event_id, teams in self.lp_rosters.items():
            ev = self.events.get(event_id, {})
            for team, listed in teams.items():
                starters = [p for p in listed if p["role"] == "player"]
                if len(starters) < 3:
                    starters += [p for p in listed if p["role"] == "substitute"]
                ids = [link_to_pid.get(p["link"], "lp:" + p["link"]) for p in starters]
                if len(ids) > 3:   # 4 listed starters: keep the 3 who played most for this team
                    ids = sorted(ids, key=lambda i: -team_usage[team][i])[:3]
                if len(set(ids)) < 3:
                    continue
                lineup[(event_id, team)] = sorted(ids[:3])
                for p in starters:
                    pid = "lp:" + p["link"]
                    if pid in ids[:3] and pid not in new_players:
                        new_players[pid] = {"player_id": pid, "name": p["name"], "liquipedia_name": p["link"],
                                            "region": None if ev.get("is_international") else ev.get("region"),
                                            "country": None, "first_seen": None, "last_seen": None}
        self.listed_lineups = [{"event_id": e, "team_id": t, "player1_id": ids[0], "player2_id": ids[1],
                                "player3_id": ids[2]} for (e, t), ids in lineup.items()]

        # 2. Use it for games without a replay.
        match_of = {m["match_id"]: m for m in self.matches}
        filled, missing = 0, Counter()
        for g in self.games:
            if g["source"] != "liquipedia":
                continue
            m = match_of[g["match_id"]]
            sides = [(side, team, lineup.get((m["event_id"], team)))
                     for side, team in (("a", m["team_a_id"]), ("b", m["team_b_id"]))]
            if not all(ids for _, _, ids in sides):
                missing[self.events.get(m["event_id"], {}).get("season")] += 1
                continue
            for side, team, ids in sides:
                self.rosters.append({"game_id": g["game_id"], "team_id": team, "side": side,
                                     "player1_id": ids[0], "player2_id": ids[1], "player3_id": ids[2],
                                     "roster_key": "|".join(ids), "n_players": 3, "has_sub": 0,
                                     "lineup_source": "liquipedia_roster"})
                for pid in ids:
                    seen = new_players.get(pid)
                    if seen and g["date"]:
                        seen["first_seen"] = min(filter(None, [seen["first_seen"], g["date"]]))
                        seen["last_seen"] = max(filter(None, [seen["last_seen"], g["date"]]))
            filled += 1
        self.players.extend(new_players.values())
        for season, n in sorted(missing.items(), key=lambda x: str(x[0])):
            self.issue("no_listed_roster", "warning", "event", season or "?",
                       f"{n} games without a replay and without a usable Liquipedia roster (no lineup)")
        log.info("Listed rosters filled %s games (%s players only known from Liquipedia); %s games still without lineup",
                 filled, len(new_players), sum(missing.values()))

    # ================= write =================
    def write(self):
        conn = connect_db()
        conn.executescript((PROJECT_ROOT / "src" / "clean" / "schema.sql").read_text(encoding="utf-8"))

        def insert(table, rows):
            if not rows:
                return
            cols = list(rows[0].keys())
            conn.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             [tuple(r[c] for c in cols) for r in rows])

        used_events = {m["event_id"] for m in self.matches} | {m["event_id"] for m in self.upcoming}
        insert("events", [e for e in self.events.values() if e["event_id"] in used_events])
        insert("teams", self.teams)
        insert("team_aliases", list({(a["alias"], a["alias_type"]): a for a in self.team_aliases}.values()))
        insert("players", self.players)
        insert("player_aliases", self.player_aliases)
        insert("matches", self.matches)
        insert("games", self.games)
        insert("rosters", self.rosters)
        insert("game_players", self.game_players)
        # Only events that are saved (have a match or an upcoming match): a new season can list rosters first.
        insert("listed_lineups", [r for r in self.listed_lineups if r["event_id"] in used_events])
        insert("upcoming_matches", [{
            "match_id": "lp:" + m["match_key"], "event_id": m["event_id"], "stage": m["stage"],
            "round": m["container_title"], "date": m["date"]["utc"], "date_has_time": int(m["date"]["has_time"]),
            "team_a_id": m["team_ids"][0], "team_b_id": m["team_ids"][1], "best_of": m["bestof"]}
            for m in self.upcoming])
        conn.executemany("INSERT INTO data_issues VALUES (?,?,?,?,?)", self.issues)
        conn.execute("INSERT INTO meta VALUES ('data_checked_at', ?)", (self.data_checked_at(),))
        conn.commit()
        conn.close()
        log.info("Wrote %s; %s data issues flagged", self.config["paths"]["db"], len(self.issues))

    def data_checked_at(self) -> str:
        """When Liquipedia was last asked for news: the newest API answer in the raw cache (every stats run
        re-asks, and the caches keep file times). The page's "Last updated" shows this, so a layout-only
        rebuild does not make old numbers look fresh."""
        api = self.raw / "liquipedia" / "api"
        newest = max((f.stat().st_mtime for f in api.rglob("*.json")), default=None) if api.exists() else None
        when = datetime.fromtimestamp(newest, timezone.utc) if newest else datetime.now(timezone.utc)
        return when.strftime("%Y-%m-%dT%H:%M:%SZ")

    def run(self):
        self.load_liquipedia()
        self.build_events()
        self.build_lp_matches()
        self.load_ballchasing()
        self.link_series()
        self.assemble()
        self.build_teams_players()
        self.fill_listed_rosters()
        self.write()


if __name__ == "__main__":
    Builder().run()
