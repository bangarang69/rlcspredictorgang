"""Prediction and prediction-log tests. The first two need a built database + trained models
(python -m src.run_all --skip-ingest) and are skipped otherwise."""
import copy

import pandas as pd
import pytest

from src.common import connect_db, load_config, project_path
from src.rating.elo import series_win_prob

CFG = load_config()
READY = project_path(CFG["paths"]["db"]).exists() and \
    (project_path(CFG["paths"]["outputs_dir"]) / "models" / "production.pkl").exists()


def fake_upcoming(conn):
    """A future rematch of the latest international series, using that event's listed lineups."""
    row = conn.execute("""SELECT m.event_id, m.team_a_id, m.team_b_id, e.season, e.tier, e.is_lan, e.region
                          FROM matches m JOIN events e USING(event_id)
                          JOIN listed_lineups la ON la.event_id = m.event_id AND la.team_id = m.team_a_id
                          JOIN listed_lineups lb ON lb.event_id = m.event_id AND lb.team_id = m.team_b_id
                          WHERE e.is_international = 1 ORDER BY m.date DESC LIMIT 1""").fetchone()
    ev, ta, tb, season, tier, lan, region = row
    return pd.DataFrame([{"match_id": "test:upcoming", "event_id": ev, "date": "2099-01-01T18:00:00Z",
                          "team_a_id": ta, "team_b_id": tb, "best_of": 7, "season": season, "tier": tier,
                          "is_lan": lan, "is_international": 1, "event_region": None, "stage_text": "Playoffs"}])


@pytest.mark.skipif(not READY, reason="needs data/rlcs.db and outputs/models/production.pkl")
def test_upcoming_prediction_is_consistent():
    from src.predict.predict import predict_matches
    conn = connect_db()
    pred = predict_matches(CFG, conn, fake_upcoming(conn))
    conn.close()
    assert len(pred) == 1
    r = pred.iloc[0]
    assert 0.02 < r["p_a_game"] < 0.98
    assert r["p_a_series"] == pytest.approx(series_win_prob(r["p_a_game"], 7))
    assert r["lineup_a_source"] == "listed for event"


@pytest.mark.skipif(not READY, reason="needs data/rlcs.db and outputs/models/production.pkl")
def test_predicting_does_not_touch_ratings():
    """Predictions run on a throw-away copy of the Elo state."""
    from src.predict.predict import predict_matches
    from src.rating.run_elo import run_elo
    conn = connect_db()
    before = run_elo(CFG, conn=conn)[1]["p_a_game"].sum()
    predict_matches(CFG, conn, fake_upcoming(conn))
    after = run_elo(CFG, conn=conn)[1]["p_a_game"].sum()
    conn.close()
    assert before == after


@pytest.mark.skipif(not READY, reason="needs data/rlcs.db and outputs/models/production.pkl")
def test_dashboard_matchup_table_matches_predictor():
    """The dashboard's any-matchup predictor (precomputed table + settings) gives the same numbers as
    python -m src.predict --team-a ... --team-b ..."""
    import argparse
    from src.predict.predict import matchup_probability, matchup_table, predict_adhoc
    conn = connect_db()
    teams = [r[0] for r in conn.execute("SELECT team_id FROM pbi_team_ratings_current ORDER BY rank LIMIT 3")]
    table = matchup_table(CFG, conn, teams)
    a, b = table["teams"][0], table["teams"][2]
    for best_of, lan, playoff in [(5, False, False), (7, True, True), (3, False, True)]:
        game, series = matchup_probability(table, a, b, best_of, lan=lan, playoff=playoff)
        args = argparse.Namespace(team_a=a, team_b=b, best_of=best_of, lan=lan, international=False, playoff=playoff)
        r = predict_adhoc(CFG, conn, args).iloc[0]
        assert game == pytest.approx(r["p_a_game"], abs=1e-4)
        assert series == pytest.approx(r["p_a_series"], abs=1e-4)
    conn.close()


def test_prediction_log_marks_final_pre_match_and_scores(tmp_path):
    import sqlite3
    from src import powerbi
    cfg = copy.deepcopy(CFG)
    cfg["powerbi"]["prediction_log_csv"] = str(tmp_path / "log.csv")
    cfg["powerbi"]["csv_dir"] = str(tmp_path / "csv")
    rows = [{c: None for c in powerbi.LOG_COLUMNS} for _ in range(3)]
    for r, at in zip(rows, ["2026-01-01T10:00:00Z", "2026-01-02T10:00:00Z", "2026-01-03T10:00:00Z"]):
        r.update(predicted_at=at, match_id="lp:m1", date="2026-01-02T18:00:00Z", team_a_id="KC", team_b_id="BDS",
                 p_a_series=0.7)
    pd.DataFrame(rows).to_csv(tmp_path / "log.csv", index=False)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE matches (match_id, games_a, games_b, winner_id, is_forfeit)")
    conn.execute("INSERT INTO matches VALUES ('lp:m1', 4, 2, 'KC', 0)")
    powerbi.refresh_prediction_log(cfg, conn)
    lg = pd.read_sql("SELECT * FROM pbi_prediction_log", conn)
    assert lg["is_final_pre_match"].tolist() == [0, 1, 0]   # the 3rd was made after the match started
    assert lg["correct"].tolist() == [1.0, 1.0, 1.0]
    assert lg["series_log_loss"].iloc[0] == pytest.approx(-__import__("math").log(0.7))
