"""Tests for the trickier linking rules in build_db, on small hand-made replays."""
from collections import Counter, defaultdict
from pathlib import Path

from src.clean.build_db import Builder


def replay(rid, title, blue_goals, orange_goals, blue_ids, orange_ids, duration=300, date="2024-02-09T16:00:00Z"):
    def side(name, goals, ids):
        return {"name": name, "goals": goals,
                "players": [{"name": f"p{i}", "id": {"platform": "steam", "id": str(i)}, "start_time": 0, "end_time": duration}
                            for i in ids]}
    return {"id": rid, "replay_title": title, "duration": duration, "date": date, "overtime": False,
            "blue": side("KC", blue_goals, blue_ids), "orange": side("SUH", orange_goals, orange_ids)}


def make_builder():
    b = Builder.__new__(Builder)  # skip loading config/files
    b.issues, b.lp_rosters = [], {}
    b.config = {"build": {"max_partial_replay_seconds": 180, "series_gap_hours": 3}}
    return b


def test_split_game_parts_are_merged_and_goals_summed():
    b = make_builder()
    b.series_replays = {"s1": [
        replay("a", "KC vs SUH G1", 3, 1, [1, 2, 3], [4, 5, 6], date="2024-02-09T16:00:00Z"),
        replay("b", "KC vs SUH G2 A", 0, 0, [1, 2, 3], [4, 5, 6], duration=60, date="2024-02-09T16:10:00Z"),
        # after the remake the teams swapped colours
        replay("c", "KC vs SUH G2 B", 2, 1, [4, 5, 6], [1, 2, 3], duration=290, date="2024-02-09T16:15:00Z"),
    ]}
    b._merge_multi_part_games()
    games = b.series_replays["s1"]
    assert len(games) == 2
    merged = games[1]
    assert merged["merged_from"] == ["b", "c"]
    assert merged["duration"] == 350
    # main part is 'c' (blue = players 4-6, scored 2); orange (1-3) scored 1 in 'c' and 0 in 'b'
    assert (merged["blue"]["goals"], merged["orange"]["goals"]) == (2, 1)


def test_team_g2_in_title_is_not_a_game_number():
    b = make_builder()
    b.series_replays = {"s1": [replay(str(n), "G2 vs BDS", 3, 1, [1, 2, 3], [4, 5, 6],
                                      date=f"2024-02-09T16:{10 * n:02d}:00Z") for n in range(3)]}
    b._merge_multi_part_games()
    assert len(b.series_replays["s1"]) == 3  # three full games, nothing merged


def test_orientation_follows_players_when_colours_swap():
    b = make_builder()
    m = {"event_id": "e", "team_ids": ["KC", "SUH"],
         "games": [{"game_number": 1, "score1": 3, "score2": 1}, {"game_number": 2, "score1": 0, "score2": 2}]}
    replays = [replay("a", "G1", 3, 1, [1, 2, 3], [4, 5, 6]),     # KC (1-3) on blue
               replay("b", "G2", 2, 0, [4, 5, 6], [1, 2, 3])]     # KC on orange this time
    assert b.orient(m, replays) == ["blue", "orange"]


def test_replay_with_disputed_score_replaces_liquipedia_game():
    """If a replay's score differs from Liquipedia's, it is the same game: don't count it twice."""
    b = make_builder()
    b.details_dir = Path("/nonexistent")   # no full stats in this test
    b.rosters, b.game_players = [], []
    b.player_seen, b.bc_team_names = defaultdict(list), defaultdict(Counter)
    m = {"event_id": "e", "team_ids": ["KC", "SUH"], "date": {"utc": "2024-02-09T16:00:00Z"},
         "games": [{"game_number": 1, "score1": 3, "score2": 1, "map": None, "overtime": False},
                   {"game_number": 2, "score1": 4, "score2": 2, "map": None, "overtime": False},
                   {"game_number": 3, "score1": 3, "score2": 0, "map": None, "overtime": False}]}
    replays = [replay("a", "G1", 3, 1, [1, 2, 3], [4, 5, 6], date="2024-02-09T16:00:00Z"),
               replay("b", "G2", 4, 3, [1, 2, 3], [4, 5, 6], date="2024-02-09T16:10:00Z")]  # Liquipedia says 4-2
    games = b._games_for_match(m, "lp:x", "KC", "SUH", replays)
    assert len(games) == 3                       # 2 replays + game 3 from Liquipedia, not 4
    assert [g["source"] for g in games] == ["ballchasing", "ballchasing", "liquipedia"]
    assert games[1]["team_b_goals"] == 3         # the replay's score wins
