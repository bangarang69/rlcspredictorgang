"""Tests for the player Elo engine, on small hand-made series."""
import copy
from datetime import datetime

import pytest

from src.common import load_config
from src.rating.elo import EloEngine, Game, Series, margin_multiplier, series_win_prob

SEASONS = ["2024", "2025"]
EU, NA = ["e1", "e2", "e3"], ["n1", "n2", "n3"]
EU_B = ["e4", "e5", "e6"]


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config()["elo"])


def series(mid, day, a, b, results, region="EU", season="2024", best_of=5):
    """results: list of (a_goals, b_goals, overtime)."""
    s = Series(mid, datetime(2024, 1, day), season, 2, False, region, best_of, "TA", "TB")
    s.games = [Game(f"{mid}g{i}", ga, gb, ot, list(a), list(b), "replay") for i, (ga, gb, ot) in enumerate(results)]
    return s


# ---------------- series probability ----------------
def test_series_probability_bo7_at_60_percent():
    assert series_win_prob(0.6, 7) == pytest.approx(0.7102, abs=1e-4)


def test_series_probability_basics():
    assert series_win_prob(0.5, 5) == pytest.approx(0.5)
    assert series_win_prob(0.7, 1) == pytest.approx(0.7)
    assert series_win_prob(0.3, 7) == pytest.approx(1 - series_win_prob(0.7, 7))
    assert series_win_prob(0.6, 7) > series_win_prob(0.6, 5) > series_win_prob(0.6, 3) > 0.6


# ---------------- margin of victory ----------------
def test_margin_multiplier(cfg):
    one_goal = margin_multiplier(1, False, 0, cfg)
    assert one_goal == pytest.approx(1.0)
    assert margin_multiplier(3, False, 0, cfg) > one_goal
    assert margin_multiplier(9, False, 0, cfg) == margin_multiplier(cfg["margin"]["max_goal_diff"], False, 0, cfg)
    assert margin_multiplier(1, True, 0, cfg) == pytest.approx(cfg["margin"]["overtime_weight"])
    # autocorrelation: a favourite's big win counts for less than an underdog's
    assert margin_multiplier(3, False, 200, cfg) < margin_multiplier(3, False, 0, cfg)


# ---------------- zero-sum ----------------
def test_regional_game_is_zero_sum(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m1", 1, EU, EU_B, [(3, 1, False), (2, 1, True), (0, 4, False)])])
    total = sum(eng.players[k].rating for k in EU + EU_B)
    assert total == pytest.approx(6 * (cfg["initial_rating"] + cfg["new_player_offset"]))


def test_cross_region_game_is_zero_sum_in_strength(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("r1", 1, EU, EU_B, [(1, 0, False)]),
             series("r2", 2, NA, ["n4", "n5", "n6"], [(1, 0, False)], region="NA")])
    before = {k: eng.strength(k) for k in EU + NA}
    eng.run([series("w1", 3, EU, NA, [(4, 0, False), (3, 2, False)], region=None)])
    gain_eu = sum(eng.strength(k) - before[k] for k in EU)
    gain_na = sum(eng.strength(k) - before[k] for k in NA)
    assert gain_eu > 0
    assert gain_eu == pytest.approx(-gain_na)
    assert eng.offsets["EU"] > cfg["regions"]["prior_offsets"]["EU"] * cfg["regions"]["prior_scale"]


# ---------------- decay and region moves ----------------
def test_offseason_regression(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m1", 1, EU, EU_B, [(1, 0, False)])])
    eng.players["e1"].rating = cfg["initial_rating"] + 200
    eng._prepare_player("e1", series("m2", 2, EU, EU_B, [], season="2025"), "TA", EU)
    keep = 1 - cfg["decay"]["offseason_regression"]
    assert eng.players["e1"].rating == pytest.approx(cfg["initial_rating"] + 200 * keep)


def test_no_regression_within_season(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m1", 1, EU, EU_B, [(1, 0, False)])])
    r = eng.players["e1"].rating
    eng._prepare_player("e1", series("m2", 20, EU, EU_B, []), "TA", EU)
    assert eng.players["e1"].rating == pytest.approx(r)


def test_region_move_keeps_strength(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m1", 1, EU, EU_B, [(1, 0, False)])])
    before = eng.strength("e1")
    eng._prepare_player("e1", series("m2", 5, ["e1", "n1", "n2"], NA, [], region="NA"), "TA", EU)
    assert eng.players["e1"].region == "NA"
    assert eng.strength("e1") == pytest.approx(before)


# ---------------- leakage ----------------
def test_no_leakage_from_future_results(cfg):
    """Changing a later series' result must not change any earlier prediction."""
    early = [series("m1", 1, EU, EU_B, [(2, 1, False)]), series("m2", 2, EU, EU_B, [(0, 3, False)])]
    late_a = series("m3", 3, EU, EU_B, [(5, 0, False)])
    late_b = series("m3", 3, EU, EU_B, [(0, 5, False)])
    rows_a = EloEngine(cfg, SEASONS).run(copy.deepcopy(early) + [late_a])
    rows_b = EloEngine(cfg, SEASONS).run(copy.deepcopy(early) + [late_b])
    assert [r["p_a_game"] for r in rows_a] == [r["p_a_game"] for r in rows_b]   # incl. m3's own pre-series p


def test_games_in_a_series_use_the_pre_series_snapshot(cfg):
    """Game 3 must not be predicted with game 1-2 results (all are pre-match predictions)."""
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m0", 1, EU, EU_B, [(3, 0, False)])])      # make the teams unequal first
    rows = eng.process_series(series("m1", 2, EU, EU_B, [(0, 3, False), (0, 2, False), (1, 0, False)]))
    assert len({r["p_a_game"] for r in rows}) == 1
    assert rows[0]["p_a_series"] == pytest.approx(series_win_prob(rows[0]["p_a_game"], 5))


def test_provisional_players_move_more(cfg):
    eng = EloEngine(cfg, SEASONS)
    eng.run([series("m1", 1, EU, EU_B, [(1, 0, False)])])
    eng.players["e1"].games = cfg["provisional"]["games"]     # veteran
    start = {k: eng.players[k].rating for k in EU}
    eng.run([series("m2", 2, EU, EU_B, [(1, 0, False)])])
    gain = {k: eng.players[k].rating - start[k] for k in EU}
    assert gain["e2"] > gain["e1"] > 0
