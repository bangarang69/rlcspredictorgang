"""Leakage tests for the point-in-time features, on small hand-made Elo rows."""
import numpy as np
import pandas as pd

from src.common import load_config
from src.features.build_features import FEATURES, compute_features

FCFG = load_config()["features"]


def game(match_id, day, a_goals, b_goals, ta="KC", tb="BDS", n=0):
    return {"game_id": f"{match_id}g{n}", "match_id": match_id, "date": f"2024-01-{day:02d}T00:00:00Z",
            "season": "2024", "team_a_id": ta, "team_b_id": tb, "team_a_strength": 1600.0, "team_b_strength": 1550.0,
            "p_a_game": 0.57, "p_a_series": 0.6, "best_of": 5, "a_won": int(a_goals > b_goals),
            "a_goals": a_goals, "b_goals": b_goals, "lineup_source": "replay", "is_first_game": int(n == 0),
            "a_players": "a1|a2|a3", "b_players": "b1|b2|b3", "a_region": "EU", "b_region": "EU",
            "a_min_strength": 1550.0, "a_max_strength": 1650.0, "b_min_strength": 1500.0, "b_max_strength": 1600.0,
            "a_min_games": 10, "a_mean_games": 10.0, "b_min_games": 10, "b_mean_games": 10.0,
            "a_new_players": 0, "b_new_players": 0, "a_provisional": 3, "b_provisional": 3}


def build(rows, scores=None):
    preds = pd.DataFrame(rows)
    ctx = pd.DataFrame({"match_id": preds["match_id"].unique(), "tier": 2, "is_lan": 0, "is_international": 0,
                        "stage_text": "Results > Swiss Stage"})
    scores = scores if scores is not None else pd.DataFrame(columns=["game_id", "player_key", "score_norm"])
    return compute_features(preds, ctx, scores, FCFG)


def test_later_results_do_not_change_earlier_features():
    early = [game("m1", 1, 3, 1), game("m1", 1, 2, 0, n=1), game("m2", 2, 1, 2)]
    a = build(early + [game("m3", 3, 5, 0)])
    b = build(early + [game("m3", 3, 0, 5)])
    pd.testing.assert_frame_equal(a[FEATURES].iloc[:4], b[FEATURES].iloc[:4])


def test_a_series_never_sees_its_own_games():
    f = build([game("m1", 1, 3, 1), game("m1", 1, 4, 0, n=1)])
    assert f["form_win_diff"].isna().all()          # no history before the first series
    assert f["h2h_share"].isna().all()
    assert (f["a_trio_games"] == 0).all()
    assert (f["a_rest_days"] == FCFG["rest_days_cap"]).all()
    # the second series sees exactly the first one's two games
    f = build([game("m1", 1, 3, 1), game("m1", 1, 4, 0, n=1), game("m2", 5, 0, 1)])
    m2 = f[f["match_id"] == "m2"].iloc[0]
    assert m2["form_win_diff"] == 1.0               # KC won 2/2 (rate 1.0) minus BDS 0/2 (rate 0.0)
    assert m2["h2h_share"] == 1.0 and m2["h2h_games"] == 2
    assert m2["a_trio_games"] == np.log1p(2)
    assert m2["a_rest_days"] == 4


def test_games_in_a_series_share_features():
    f = build([game("m1", 1, 3, 1), game("m2", 2, 3, 1), game("m2", 2, 0, 2, n=1), game("m2", 2, 1, 0, n=2)])
    m2 = f[f["match_id"] == "m2"]
    assert (m2[FEATURES].nunique(dropna=False) == 1).all()


def test_player_form_uses_only_past_games():
    scores = pd.DataFrame([{"game_id": f"m{i}g0", "player_key": p, "score_norm": 500.0 if p.startswith("a") else 300.0}
                           for i in range(1, 4) for p in ("a1", "a2", "a3", "b1", "b2", "b3")])
    f = build([game(f"m{i}", i, 2, 1) for i in range(1, 5)], scores)
    assert f["player_form_diff"].iloc[:3].isna().all()   # needs 3 past games per player
    assert f["player_form_diff"].iloc[3] == 200.0
