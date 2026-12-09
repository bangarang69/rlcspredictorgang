"""Player-based Elo for RLCS.

How it works, in one pass over every series in date order:
- Each player has a within-region rating. Their strength = rating + their region's offset.
  A team's strength = the average strength of the 3 players in that game.
- Before a series, ratings are frozen. Every game in the series is predicted from that snapshot
  (exactly what is known before the match), and the updates are applied when the series ends.
  So no game is ever predicted with information from itself or anything after it.
- Update per game: delta = K * margin * (result - p). The winning team's average goes up by delta,
  the loser's down by delta (zero-sum). Within a team, provisional (new) players take a bigger share.
- Cross-region games also move the two regions' offsets, which shifts every player in those regions.
- Before a player's first game of a new season (or after a long break) their rating regresses
  toward the initial rating.

All parameters come from the `elo` section of config.yaml.
"""
from __future__ import annotations

import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from math import comb


# ---------------- probability helpers ----------------
def expected_score(diff: float, scale: float) -> float:
    """P(team A wins a game) when A is `diff` rating points stronger."""
    return 1.0 / (1.0 + 10 ** (-diff / scale))


def series_win_prob(p: float, best_of: int) -> float:
    """Exact P(team A wins a best-of-n series) when each game is won with probability p.
    A needs w = (n+1)/2 wins; sum over how many games k (< w) B wins before A's w-th win."""
    w = (best_of + 1) // 2
    return sum(comb(w - 1 + k, k) * p ** w * (1 - p) ** k for k in range(w))


def margin_multiplier(goal_diff: int, overtime: bool, winner_edge: float, cfg: dict) -> float:
    """1.0 for a 1-goal regulation win between equal teams; bigger for bigger wins.
    The autocorrelation term shrinks the multiplier when the favourite wins big (they were
    expected to), so favourites' ratings do not inflate over time."""
    m = cfg["margin"]
    if not m["enabled"]:
        return 1.0
    if overtime:
        base = m["overtime_weight"]
    else:
        d = min(abs(goal_diff), m["max_goal_diff"])
        base = math.log(d + 1) / math.log(2)
    return base * m["autocorr_a"] / (m["autocorr_a"] + m["autocorr_b"] * max(winner_edge, 0.0))


# ---------------- data ----------------
@dataclass
class Game:
    game_id: str
    a_goals: int
    b_goals: int
    overtime: bool
    a_players: list
    b_players: list
    lineup_source: str


@dataclass
class Series:
    match_id: str
    date: datetime
    season: str
    tier: int
    is_lan: bool
    event_region: str | None     # None for international events
    best_of: int | None
    team_a: str
    team_b: str
    games: list = field(default_factory=list)


def load_series(conn: sqlite3.Connection, use_listed_rosters: bool = True) -> list[Series]:
    """Every non-forfeit series with its games and lineups, in date order.
    Player key = Liquipedia page when known (merges a player's alt accounts), else account id."""
    key = dict(conn.execute("SELECT player_id, COALESCE(liquipedia_name, player_id) FROM players"))
    rows = conn.execute("""
        SELECT m.match_id, COALESCE(MIN(g.date) OVER (PARTITION BY m.match_id), m.date) AS start,
               e.season, e.tier, e.is_lan, e.is_international, e.region, m.best_of, m.team_a_id, m.team_b_id,
               g.game_id, g.game_number, g.team_a_goals, g.team_b_goals, g.overtime,
               ra.player1_id, ra.player2_id, ra.player3_id, rb.player1_id, rb.player2_id, rb.player3_id,
               ra.lineup_source
        FROM matches m JOIN events e USING(event_id) JOIN games g USING(match_id)
        LEFT JOIN rosters ra ON ra.game_id = g.game_id AND ra.side = 'a'
        LEFT JOIN rosters rb ON rb.game_id = g.game_id AND rb.side = 'b'
        WHERE m.is_forfeit = 0
        ORDER BY start, m.match_id, g.game_number""").fetchall()
    series: dict[str, Series] = {}
    for r in rows:
        (mid, start, season, tier, lan, intl, region, bo, ta, tb, gid, _n, ga, gb, ot,
         a1, a2, a3, b1, b2, b3, src) = r
        if start is None:
            continue
        s = series.get(mid)
        if s is None:
            s = series[mid] = Series(mid, datetime.fromisoformat(start.replace("Z", "")), season, tier, bool(lan),
                                     None if intl else region, bo, ta, tb)
        a = [key.get(p, p) for p in (a1, a2, a3) if p]
        b = [key.get(p, p) for p in (b1, b2, b3) if p]
        if src == "liquipedia_roster" and not use_listed_rosters:
            a, b = [], []
        s.games.append(Game(gid, ga, gb, bool(ot), a, b, src or "none"))
    return list(series.values())


def team_home_regions(conn: sqlite3.Connection) -> dict:
    """Fallback home region for a player first seen at an international event: their team's region."""
    return dict(conn.execute("SELECT team_id, region FROM teams"))


# ---------------- engine ----------------
@dataclass
class Player:
    rating: float
    region: str
    games: int = 0
    last_date: datetime | None = None
    last_season: str | None = None


class EloEngine:
    def __init__(self, cfg: dict, season_order: list[str], team_regions: dict | None = None):
        self.cfg = cfg
        self.season_index = {s: i for i, s in enumerate(season_order)}
        self.team_regions = team_regions or {}
        reg = cfg["regions"]
        self.offsets = {r: v * reg["prior_scale"] for r, v in reg["prior_offsets"].items()}
        self.players: dict[str, Player] = {}
        self.record_history = False
        self.history: list[dict] = []   # one row per player per series, when record_history is on

    # ----- player state -----
    def offset(self, region: str) -> float:
        return self.offsets.setdefault(region, 0.0)

    def strength(self, key: str) -> float:
        p = self.players[key]
        return p.rating + self.offset(p.region)

    def _prepare_player(self, key: str, series: Series, team_id: str, teammates: list):
        """Create a new player, or apply decay and region moves before their next series."""
        c = self.cfg
        if series.event_region:
            region = series.event_region
        elif key in self.players:
            region = self.players[key].region
        else:   # first seen at an international: take teammates' region, else the team's
            known = Counter(self.players[t].region for t in teammates if t in self.players)
            region = known.most_common(1)[0][0] if known else (self.team_regions.get(team_id) or "UNK")
        p = self.players.get(key)
        if p is None:
            self.players[key] = Player(c["initial_rating"] + c["new_player_offset"], region)
            return
        # Offseason regression: once per season boundary crossed.
        seasons_crossed = self.season_index.get(series.season, 0) - self.season_index.get(p.last_season, 0)
        keep = (1 - c["decay"]["offseason_regression"]) ** max(seasons_crossed, 0)
        # Inactivity regression beyond the grace period.
        idle_days = (series.date - p.last_date).days if p.last_date else 0
        extra = max(0, idle_days - c["decay"]["inactivity_grace_days"]) / 30
        keep *= (1 - c["decay"]["inactivity_regression_per_30d"]) ** extra
        p.rating = c["initial_rating"] + (p.rating - c["initial_rating"]) * keep
        # Moved region (e.g. a SAM player joining an NA team): keep their absolute strength.
        if region != p.region:
            p.rating += self.offset(p.region) - self.offset(region)
            p.region = region

    def _provisional_factor(self, key: str) -> float:
        prov = self.cfg["provisional"]
        done = min(self.players[key].games / prov["games"], 1.0) if prov["games"] else 1.0
        return prov["k_multiplier"] + (1.0 - prov["k_multiplier"]) * done

    def _team_region(self, keys: list) -> str:
        return Counter(self.players[k].region for k in keys).most_common(1)[0][0]

    # ----- one series -----
    def process_series(self, s: Series) -> list[dict]:
        """Predict every game of the series from the pre-series snapshot, then apply updates.
        Returns one prediction row per game that has full lineups."""
        c = self.cfg
        playable = [g for g in s.games if len(g.a_players) == 3 and len(g.b_players) == 3]
        if not playable:
            return []
        prepared = set()
        for g in playable:
            for team_id, side in ((s.team_a, g.a_players), (s.team_b, g.b_players)):
                for k in side:
                    if k not in prepared:
                        self._prepare_player(k, s, team_id, side)
                        prepared.add(k)
        # Frozen snapshot: everything below reads strengths captured here.
        snap = {k: self.strength(k) for g in playable for k in g.a_players + g.b_players}
        k_mult = c["k_base"] * c["tier_k_multiplier"].get(s.tier, 1.0) * (c["lan_k_multiplier"] if s.is_lan else 1.0)
        rows, rating_changes, offset_changes = [], Counter(), Counter()
        p_series = None
        for i, g in enumerate(playable):
            ra = sum(snap[k] for k in g.a_players) / 3
            rb = sum(snap[k] for k in g.b_players) / 3
            p = expected_score(ra - rb, c["scale"])
            if i == 0 and s.best_of:
                p_series = series_win_prob(p, s.best_of)
            a_won = g.a_goals > g.b_goals
            edge = (ra - rb) if a_won else (rb - ra)
            delta = k_mult * margin_multiplier(g.a_goals - g.b_goals, g.overtime, edge, c) * ((1.0 if a_won else 0.0) - p)
            self._distribute(delta, g.a_players, g.b_players, rating_changes, offset_changes)
            rows.append({"game_id": g.game_id, "match_id": s.match_id, "date": s.date.isoformat() + "Z",
                         "season": s.season, "team_a_id": s.team_a, "team_b_id": s.team_b,
                         "team_a_strength": round(ra, 1), "team_b_strength": round(rb, 1),
                         "p_a_game": p, "p_a_series": p_series, "best_of": s.best_of,
                         "a_won": int(a_won), "a_goals": g.a_goals, "b_goals": g.b_goals,
                         "lineup_source": g.lineup_source, "is_first_game": int(i == 0),
                         **self._lineup_detail("a", g.a_players, snap), **self._lineup_detail("b", g.b_players, snap)})
        # Apply at the end of the series.
        team_of = {k: s.team_a for g in playable for k in g.a_players}
        team_of.update({k: s.team_b for g in playable for k in g.b_players})
        for k, d in rating_changes.items():
            self.players[k].rating += d
            if self.record_history:
                pl = self.players[k]
                self.history.append({"player_key": k, "team_id": team_of[k], "match_id": s.match_id, "date": s.date.isoformat() + "Z",
                                     "season": s.season, "region": pl.region,
                                     "strength_before": round(snap[k], 2), "rating_change": round(d, 2)})
        for r, d in offset_changes.items():
            self.offsets[r] = self.offset(r) + d
        played = Counter(k for g in playable for k in set(g.a_players + g.b_players))
        for k, n in played.items():
            pl = self.players[k]
            pl.games += n
            pl.last_season = s.season
            pl.last_date = s.date
        return rows

    def _lineup_detail(self, side: str, keys: list, snap: dict) -> dict:
        """Pre-series facts about one lineup, used as model features (Phase 3)."""
        games = [self.players[k].games for k in keys]
        return {f"{side}_players": "|".join(sorted(keys)),
                f"{side}_region": self._team_region(keys),
                f"{side}_min_strength": round(min(snap[k] for k in keys), 1),
                f"{side}_max_strength": round(max(snap[k] for k in keys), 1),
                f"{side}_min_games": min(games), f"{side}_mean_games": sum(games) / 3,
                f"{side}_new_players": sum(n == 0 for n in games),
                f"{side}_provisional": sum(n < self.cfg["provisional"]["games"] for n in games)}

    def _distribute(self, delta: float, a_keys: list, b_keys: list, rating_changes: Counter, offset_changes: Counter):
        """Team A's average strength moves +delta, team B's -delta (exactly zero-sum).
        Cross-region: part of it moves the region offsets; the rest goes to the players,
        weighted toward provisional players."""
        reg_a, reg_b = self._team_region(a_keys), self._team_region(b_keys)
        share = self.cfg["regions"]["international_share"] if reg_a != reg_b else 0.0
        game_offsets = {reg_a: share * delta, reg_b: -share * delta} if share else {}
        for r, d in game_offsets.items():
            offset_changes[r] += d
        for keys, team_delta in ((a_keys, delta), (b_keys, -delta)):
            # What these players already gain or lose through their region's offset moving.
            via_offset = sum(game_offsets.get(self.players[k].region, 0.0) for k in keys)
            remaining = 3 * team_delta - via_offset
            weights = {k: self._provisional_factor(k) for k in keys}
            total = sum(weights.values())
            for k in keys:
                rating_changes[k] += remaining * weights[k] / total

    def run(self, series_list: list[Series]) -> list[dict]:
        rows = []
        for s in series_list:
            rows.extend(self.process_series(s))
        return rows
