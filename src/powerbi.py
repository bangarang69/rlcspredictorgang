"""Power BI tables, written to data/rlcs.db and as CSVs in outputs/powerbi/.

    python -m src.powerbi        # rebuild ratings tables + refresh the prediction log results

pbi_player_ratings_history  one row per player per series: strength before/after, team, event
pbi_team_ratings_current    active teams, current lineup and strength, ranks, recent form
pbi_predictions_upcoming    latest predictions for scheduled matches (written by predict.py)
pbi_prediction_log          every prediction ever made by the scheduled run, with the result once known

The prediction log's source of truth is data/prediction_log.csv, so it survives DB rebuilds.
"""
from __future__ import annotations


import numpy as np
import pandas as pd

from src.common import connect_db, get_logger, load_config, project_path
from src.rating.run_elo import run_elo

log = get_logger("powerbi")


def save(cfg, conn, name: str, df: pd.DataFrame):
    df.to_sql(name, conn, if_exists="replace", index=False)
    csv_dir = project_path(cfg["powerbi"]["csv_dir"])
    csv_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8")
    log.info("%s: %s rows", name, len(df))


def names(conn) -> dict:
    """player key -> display name (latest in-game name, else the Liquipedia page name)."""
    d = {}
    for key, name, lp in conn.execute("SELECT COALESCE(liquipedia_name, player_id), name, liquipedia_name FROM players "
                                      "ORDER BY last_seen"):
        d[key] = name or lp or key
    return d


# ---------------- predictions ----------------
LOG_COLUMNS = ["predicted_at", "match_id", "event_name", "stage", "date", "best_of", "team_a_id", "team_b_id",
               "team_a_players", "team_b_players", "lineup_a_source", "lineup_b_source",
               "p_a_series", "p_b_series", "p_a_game", "p_a_game_elo", "favourite", "model", "model_trained_through"]
def write_predictions(cfg, conn, pred: pd.DataFrame):
    """Upcoming table (replaced every run) + append to the prediction log."""
    nm = names(conn)
    cols = LOG_COLUMNS
    if pred.empty:
        upcoming = pd.DataFrame(columns=cols)
    else:
        meta = pd.read_sql("""SELECT u.match_id, e.name AS event_name, u.stage FROM upcoming_matches u
                              JOIN events e USING(event_id)""", conn)
        upcoming = pred.merge(meta, on="match_id", how="left")
        upcoming["team_a_players"] = upcoming["a_players"].map(lambda s: ", ".join(nm.get(k, k) for k in s.split("|")))
        upcoming["team_b_players"] = upcoming["b_players"].map(lambda s: ", ".join(nm.get(k, k) for k in s.split("|")))
        upcoming["p_b_series"] = 1 - upcoming["p_a_series"]
        upcoming["favourite"] = np.where(upcoming["p_a_series"] >= 0.5, upcoming["team_a_id"], upcoming["team_b_id"])
        upcoming = upcoming[cols]
    save(cfg, conn, "pbi_predictions_upcoming", upcoming)

    log_path = project_path(cfg["powerbi"]["prediction_log_csv"])
    old = pd.read_csv(log_path, keep_default_na=False, na_values=[""]) if log_path.exists() else pd.DataFrame(columns=cols)
    combined = pd.concat([old[cols] if len(old) else old, upcoming], ignore_index=True) if len(upcoming) else old
    log_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(log_path, index=False, encoding="utf-8")
    refresh_prediction_log(cfg, conn)


def refresh_prediction_log(cfg, conn):
    """Attach results to logged predictions and mark the last prediction made before each match."""
    log_path = project_path(cfg["powerbi"]["prediction_log_csv"])
    if not log_path.exists():   # nothing predicted yet: an empty table with the right columns
        log_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(log_path, index=False)
    lg = pd.read_csv(log_path, keep_default_na=False, na_values=[""])
    results = pd.read_sql("SELECT match_id, games_a, games_b, winner_id, is_forfeit FROM matches", conn)
    lg = lg.merge(results, on="match_id", how="left")
    lg["result_known"] = lg["winner_id"].notna() & (lg["is_forfeit"] != 1)
    lg["a_won_series"] = np.where(lg["result_known"], (lg["winner_id"] == lg["team_a_id"]).astype(float), np.nan)
    lg["correct"] = np.where(lg["result_known"], ((lg["p_a_series"] >= 0.5) == (lg["a_won_series"] == 1)).astype(float), np.nan)
    p = lg["p_a_series"].clip(1e-12, 1 - 1e-12)
    lg["series_log_loss"] = np.where(lg["result_known"], -(lg["a_won_series"] * np.log(p) + (1 - lg["a_won_series"]) * np.log(1 - p)), np.nan)
    before = lg[lg["predicted_at"] < lg["date"]]
    last = before.groupby("match_id")["predicted_at"].transform("max")
    lg["is_final_pre_match"] = 0
    lg.loc[before.index[before["predicted_at"] == last], "is_final_pre_match"] = 1
    save(cfg, conn, "pbi_prediction_log", lg)


# ---------------- ratings ----------------
def ratings_tables(cfg, conn):
    engine, preds = run_elo(cfg, conn=conn, record_history=True)
    nm = names(conn)
    events = pd.read_sql("SELECT m.match_id, e.name AS event_name, e.is_lan FROM matches m JOIN events e USING(event_id)", conn)

    hist = pd.DataFrame(engine.history)
    hist["player_name"] = hist["player_key"].map(lambda k: nm.get(k, k))
    hist["rating_after"] = hist["strength_before"] + hist["rating_change"]
    hist = hist.rename(columns={"strength_before": "rating_before"}).merge(events, on="match_id", how="left")
    save(cfg, conn, "pbi_player_ratings_history",
         hist[["date", "season", "event_name", "match_id", "player_key", "player_name", "team_id", "region",
               "rating_before", "rating_change", "rating_after"]])

    # Current team ratings: each active team's latest lineup at today's player strengths.
    p = preds.copy()
    p["date_ts"] = pd.to_datetime(p["date"]).dt.tz_localize(None)
    latest = p["date_ts"].max()
    long = pd.concat([
        p[["date_ts", "match_id", "team_a_id", "a_players", "a_won", "team_a_strength"]].rename(
            columns={"team_a_id": "team_id", "a_players": "players", "team_a_strength": "strength_then"}),
        p[["date_ts", "match_id", "team_b_id", "b_players", "a_won", "team_b_strength"]].rename(
            columns={"team_b_id": "team_id", "b_players": "players", "team_b_strength": "strength_then"}).assign(
            a_won=lambda d: 1 - d["a_won"])], ignore_index=True).rename(columns={"a_won": "won"})
    long = long.sort_values("date_ts")
    active = long[long["date_ts"] >= latest - pd.Timedelta(days=cfg["powerbi"]["active_days"])]
    recent = long[long["date_ts"] >= latest - pd.Timedelta(days=cfg["powerbi"]["form_days"])]
    form = recent.groupby("team_id").agg(games_recent=("won", "size"), win_rate_recent=("won", "mean"))
    teams = pd.read_sql("SELECT team_id, name, region FROM teams", conn).set_index("team_id")
    rows = []
    for team, g in active.groupby("team_id"):
        last = g.iloc[-1]
        keys = last["players"].split("|")
        strengths = [engine.strength(k) for k in keys if k in engine.players]
        rows.append({"team_id": team, "team_name": teams["name"].get(team, team), "region": teams["region"].get(team),
                     "rating": round(float(np.mean(strengths)), 1) if strengths else None,
                     "players": ", ".join(nm.get(k, k) for k in keys), "last_played": last["date_ts"].strftime("%Y-%m-%d"),
                     "best_player_rating": round(max(strengths), 1) if strengths else None})
    cur = pd.DataFrame(rows).join(form, on="team_id")
    cur["rank"] = cur["rating"].rank(ascending=False, method="min").astype(int)
    cur["rank_in_region"] = cur.groupby("region")["rating"].rank(ascending=False, method="min").astype("Int64")
    cur["ratings_as_of"] = latest.strftime("%Y-%m-%d")
    save(cfg, conn, "pbi_team_ratings_current", cur.sort_values("rank"))


def main():
    cfg = load_config()
    conn = connect_db()
    ratings_tables(cfg, conn)
    refresh_prediction_log(cfg, conn)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
