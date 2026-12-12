"""Local dashboard: one self-contained HTML page built from the pbi_ tables. No server, works offline.

    python -m src.dashboard          # writes outputs/dashboard.html
    python -m src.dashboard --open   # ...and opens it in your browser

run_all rebuilds it at the end of every run, so reloading the page shows the latest numbers.
The page itself is src/dashboard_template.html; this script only fills in the data.
"""
from __future__ import annotations

import argparse
import base64
import json
import sqlite3
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import connect_db, get_logger, load_config, project_path
from src.api_usage import page_quota
from src.odds import load_state, match_odds
from src.ingest.logos import page_logos
from src.rating.run_elo import run_elo

log = get_logger("dashboard")
TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def table(conn, sql: str) -> pd.DataFrame:
    """Read a table, or an empty frame if it doesn't exist yet (e.g. evaluation never run)."""
    try:
        return pd.read_sql(sql, conn)
    except Exception as e:  # pandas wraps sqlite's "no such table"
        log.warning("dashboard: skipped a section (%s)", e)
        return pd.DataFrame()


def records(df: pd.DataFrame) -> list:
    """DataFrame -> list of dicts with NaN as null (JSON has no NaN)."""
    return json.loads(df.to_json(orient="records"))


def team_history(conn, current: pd.DataFrame, smooth: int) -> dict:
    """team -> [[day, rating], ...]: the mean rating of the 3 players after each series, one point per day,
    ending with today's rating so the line ends where the rankings table says. A rolling median over
    `smooth` series stops one series with a stand-in from spiking the line."""
    h = table(conn, "SELECT date, match_id, team_id, rating_after FROM pbi_player_ratings_history")
    if h.empty:
        return {}
    h = h[h["team_id"].isin(current["team_id"])]
    s = h.groupby(["team_id", "match_id", "date"], as_index=False)["rating_after"].mean().sort_values("date")
    s["rating_after"] = s.groupby("team_id")["rating_after"].transform(
        lambda r: r.rolling(smooth, min_periods=1).median())
    s["day"] = s["date"].str[:10]
    s = s.groupby(["team_id", "day"]).tail(1)
    out = {t: [[d, round(r, 1)] for d, r in zip(g["day"], g["rating_after"])] for t, g in s.groupby("team_id")}
    for t, rating, as_of in current[["team_id", "rating", "ratings_as_of"]].itertuples(index=False):
        if t in out and pd.notna(rating) and out[t][-1][0] <= as_of:
            out[t].append([as_of, round(float(rating), 1)])
    return out


def player_data(conn, cfg) -> tuple[list, dict]:
    """Active players (played within powerbi.active_days of the latest result) with their current rating,
    and each one's rating after every series (one point per day)."""
    h = table(conn, """SELECT date, player_key, player_name, team_id, region, rating_after
                       FROM pbi_player_ratings_history ORDER BY date""")
    if h.empty:
        return [], {}
    h["day"] = h["date"].str[:10]
    latest = pd.Timestamp(h["day"].max())
    cutoff = (latest - pd.Timedelta(days=cfg["powerbi"]["active_days"])).strftime("%Y-%m-%d")
    last = h.groupby("player_key").tail(1)
    p = last[last["day"] >= cutoff].copy()
    p["series"] = p["player_key"].map(h.groupby("player_key").size())
    # Current rating = rating + today's region offset (offsets keep moving with other teams' international
    # results), the same basis as the team ratings, so a team's rating is exactly its players' average.
    engine, _ = run_elo(cfg, conn=conn)
    p["rating"] = [round(engine.strength(k), 1) if k in engine.players else round(r, 1)
                   for k, r in zip(p["player_key"], p["rating_after"])]
    p = p.sort_values("rating", ascending=False)
    p["rank"] = p["rating"].rank(ascending=False, method="min").astype(int)
    p["rank_in_region"] = p.groupby("region")["rating"].rank(ascending=False, method="min").astype(int)
    players = records(p.rename(columns={"player_name": "name", "day": "last_played"})[
        ["player_key", "name", "team_id", "region", "rating", "series", "last_played", "rank", "rank_in_region"]])
    hist = h[h["player_key"].isin(p["player_key"])].groupby(["player_key", "day"]).tail(1)
    history = {k: [[d, round(r)] for d, r in zip(g["day"], g["rating_after"])] for k, g in hist.groupby("player_key")}
    as_of = latest.strftime("%Y-%m-%d")
    for k, r in zip(p["player_key"], p["rating"]):     # end each line at the current rating
        if k in history and history[k][-1][0] <= as_of:
            history[k].append([as_of, round(r)])
    return players, history


def calibration(p_fav: pd.Series, fav_won: pd.Series, bins: int) -> list:
    """Favourite's predicted chance vs how often they actually won, in equal-width bins from 50% to 100%."""
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(p_fav, edges) - 1, 0, bins - 1)
    rows = []
    for i in range(bins):
        m = idx == i
        if m.sum():
            rows.append({"lo": edges[i], "hi": edges[i + 1], "predicted": float(p_fav[m].mean()),
                         "actual": float(fav_won[m].mean()), "n": int(m.sum())})
    return rows


def predictions_by_match(conn) -> pd.DataFrame:
    """Every prediction made without seeing the match: the holdout season (model trained only on earlier
    seasons, Phase 4) and the daily run's last prediction before each match. One row per series."""
    hold = table(conn, """SELECT match_id, team_a_id AS pred_a, MIN(p_a_series_primary) AS p_series,
                                 MIN(p_a_game_primary) AS p_game,
                                 SUM((p_a_game_primary >= 0.5) = (a_won = 1)) AS games_right, COUNT(*) AS games_n
                          FROM holdout_predictions GROUP BY match_id""")
    hold["source"] = "test"
    lg = table(conn, "SELECT * FROM pbi_prediction_log")
    live = pd.DataFrame(columns=hold.columns)
    if not lg.empty:
        final = lg[lg["is_final_pre_match"] == 1]
        g = table(conn, "SELECT match_id, team_a_goals, team_b_goals FROM games WHERE team_a_goals IS NOT NULL")
        g = g.merge(final[["match_id", "p_a_game"]], on="match_id")
        g["right"] = (g["p_a_game"] >= 0.5) == (g["team_a_goals"] > g["team_b_goals"])
        right = g.groupby("match_id")["right"].agg(games_right="sum", games_n="size").reset_index()
        live = final.rename(columns={"team_a_id": "pred_a", "p_a_series": "p_series", "p_a_game": "p_game"})[
            ["match_id", "pred_a", "p_series", "p_game"]].merge(right, on="match_id", how="left").assign(source="live")
    both = pd.concat([hold, live], ignore_index=True).drop_duplicates("match_id", keep="last")
    return both


def match_history(conn, cfg) -> dict:
    """All finished series (newest first) with game scores, plus the pre-match prediction where one exists.
    Compact arrays (team and event names as indexes) keep the page small."""
    m = table(conn, """SELECT m.match_id, m.date, m.date_has_time, e.season, e.name AS event,
                              TRIM(COALESCE(m.stage, '') || ' ' || COALESCE(m.round, '')) AS stage,
                              m.team_a_id, m.team_b_id, m.best_of, m.games_a, m.games_b, m.winner_id, m.is_forfeit
                       FROM matches m JOIN events e USING(event_id)
                       WHERE m.winner_id IS NOT NULL ORDER BY m.date DESC, m.match_id""")
    if m.empty:
        return {"teams": [], "events": [], "rows": [], "record": None}
    games = table(conn, """SELECT match_id, team_a_goals, team_b_goals, overtime FROM games
                           ORDER BY match_id, game_number""")
    games_by = {k: [[a, b, int(o or 0)] for a, b, o in zip(g["team_a_goals"], g["team_b_goals"], g["overtime"])]
                for k, g in games.groupby("match_id")}
    preds = predictions_by_match(conn).set_index("match_id")
    teams = sorted(set(m["team_a_id"]) | set(m["team_b_id"]))
    events = list(dict.fromkeys(m["event"]))
    t_idx, e_idx = {t: i for i, t in enumerate(teams)}, {e: i for i, e in enumerate(events)}

    def num(x, nd=4):
        return None if pd.isna(x) else round(float(x), nd)

    rows, scored = [], []
    for r in m.itertuples(index=False):
        winner = "a" if r.winner_id == r.team_a_id else "b" if r.winner_id == r.team_b_id else None
        pred = None
        if r.match_id in preds.index:
            p = preds.loc[r.match_id]
            flip = p["pred_a"] != r.team_a_id          # stored the other way round: express for this row's team A
            ps, pg = (1 - p["p_series"], 1 - p["p_game"]) if flip else (p["p_series"], p["p_game"])
            pred = [num(ps), num(pg), p["source"], None if pd.isna(p["games_right"]) else int(p["games_right"]),
                    None if pd.isna(p["games_n"]) else int(p["games_n"])]
            if winner and not r.is_forfeit:
                scored.append((ps, winner == "a", pred[3] or 0, pred[4] or 0, p["source"]))
        date = (r.date or "")[:16 if r.date_has_time else 10]     # a few old series have no date
        rows.append([date, r.season, e_idx[r.event], r.stage or "",
                     t_idx[r.team_a_id], t_idx[r.team_b_id], None if pd.isna(r.best_of) else int(r.best_of),
                     None if pd.isna(r.games_a) else int(r.games_a), None if pd.isna(r.games_b) else int(r.games_b),
                     winner, int(r.is_forfeit or 0), games_by.get(r.match_id, []), pred])

    record = None
    if scored:
        sc = pd.DataFrame(scored, columns=["p", "a_won", "g_right", "g_n", "source"])
        fav_won = np.where(sc["p"] >= 0.5, sc["a_won"], ~sc["a_won"]).astype(float)
        record = {"series": len(sc), "series_accuracy": float(fav_won.mean()),
                  "games": int(sc["g_n"].sum()), "game_accuracy": float(sc["g_right"].sum() / max(sc["g_n"].sum(), 1)),
                  "test_series": int((sc["source"] == "test").sum()), "live_series": int((sc["source"] == "live").sum()),
                  "test_season": ", ".join(cfg["elo"]["evaluation"]["holdout_seasons"]),
                  "calibration": calibration(pd.Series(np.maximum(sc["p"], 1 - sc["p"])), pd.Series(fav_won),
                                             cfg["dashboard"]["calibration_bins"])}
    return {"teams": teams, "events": events, "rows": rows, "record": record}


def about_facts(conn, cfg) -> dict:
    """Numbers quoted on the About page, so it stays true as data grows."""
    n = conn.execute("""SELECT COUNT(DISTINCT m.match_id), COUNT(g.game_id), MIN(e.season), MAX(e.season)
                        FROM matches m JOIN events e USING(event_id) LEFT JOIN games g USING(match_id)
                        WHERE m.winner_id IS NOT NULL""").fetchone()
    players = conn.execute("SELECT COUNT(DISTINCT COALESCE(liquipedia_name, player_id)) FROM players").fetchone()[0]
    ev = cfg["elo"]["evaluation"]
    return {"series": n[0], "games": n[1], "first_season": n[2], "last_season": n[3], "players": players,
            "burn_in": ev["burn_in_seasons"], "tune": ev["tune_seasons"], "holdout": ev["holdout_seasons"],
            "k": cfg["elo"]["k_base"], "scale": cfg["elo"]["scale"], "features": 27,
            "provisional_games": cfg["elo"]["provisional"]["games"],
            "offseason": cfg["elo"]["decay"]["offseason_regression"], "model": cfg["models"]["primary_model"]}


def data_checked_at(conn) -> str | None:
    """When the stats update last checked Liquipedia (src.clean.build_db); None for a database built before
    this was recorded, and the page then falls back to the build time."""
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'data_checked_at'").fetchone()
    except sqlite3.OperationalError:     # no meta table yet
        return None
    return row[0] if row else None


def build(cfg, conn) -> dict:
    current = table(conn, "SELECT * FROM pbi_team_ratings_current ORDER BY rank")
    upcoming = table(conn, """SELECT p.*, u.date_has_time FROM pbi_predictions_upcoming p
                              LEFT JOIN upcoming_matches u USING(match_id) ORDER BY p.date""")
    dcfg = cfg["dashboard"]
    upcoming_rows = records(upcoming)
    odds_state = load_state(project_path(cfg["odds"]["file"]))
    market = match_odds(upcoming_rows, odds_state, cfg)
    for u in upcoming_rows:
        u["market"] = market.get(u["match_id"], [])
    if upcoming_rows:
        log.info("dashboard: market odds for %s of %s upcoming matches", len(market), len(upcoming_rows))
    players, player_history = player_data(conn, cfg)
    from src.predict.predict import matchup_table
    try:
        matchups = matchup_table(cfg, conn, current["team_id"].tolist()) if len(current) else None
    except FileNotFoundError:      # no trained model yet
        matchups = None
    return {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stats_at": data_checked_at(conn),
        "ratings_as_of": current["ratings_as_of"].iloc[0] if len(current) else None,
        "settings": {"default_teams": dcfg["default_chart_teams"], "max_teams": dcfg["max_chart_teams"],
                     "form_days": cfg["powerbi"]["form_days"], "active_days": cfg["powerbi"]["active_days"], "smooth": dcfg["chart_smoothing_series"],
                     "accuracy_window": dcfg.get("accuracy_window", 100),
                     "stale_hours": dcfg["stale_after_hours"], "page_rows": dcfg["rows_per_page"],
                     "default_best_of": cfg["predict"]["default_best_of"], "value_min_edge": dcfg["value_min_edge"],
                     "my_bookmaker": dcfg["my_bookmaker"], "odds_fetched_at": odds_state.get("fetched_at")},
        "teams": records(current.drop(columns=["ratings_as_of"])) if len(current) else [],
        "history": team_history(conn, current, dcfg["chart_smoothing_series"]) if len(current) else {},
        "players": players,
        "player_history": player_history,
        "upcoming": upcoming_rows,
        "matches": match_history(conn, cfg),
        "matchups": matchups,
        "about": about_facts(conn, cfg),
        "logos": page_logos(),
        "quota": page_quota(odds_state, cfg),
    }


def data_uri(path: Path) -> str:
    mime = "image/svg+xml" if path.suffix == ".svg" else f"image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')}"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def logo_tag(cfg) -> str:
    """The header logo as an inline image, so the page stays a single file. Empty if the file is missing."""
    path = project_path(cfg["dashboard"]["logo"])
    if not path.exists():
        log.warning("dashboard: logo %s not found; header shows text only", path)
        return ""
    light = project_path(cfg["dashboard"].get("logo_light", "assets/logo-light.png"))
    if not light.exists():
        return f'<img class="logo" src="{data_uri(path)}" alt="">'
    # white emblem: the light theme gets the outlined copy, the dark theme the plain one (CSS picks)
    return (f'<img class="logo lt" src="{data_uri(light)}" alt="">'
            f'<img class="logo dk" src="{data_uri(path)}" alt="">')


def favicon_tag(cfg) -> str:
    """The browser tab icon, inlined like the logo. Empty if the file is missing."""
    path = project_path(cfg["dashboard"].get("favicon", "assets/favicon.png"))
    if not path.exists():
        log.warning("dashboard: favicon %s not found; tab shows the browser default", path)
        return ""
    return f'<link rel="icon" href="{data_uri(path)}">'


def write(cfg, data: dict) -> Path:
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")   # safe inside a <script> tag
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DASHBOARD_DATA__", blob)
    html = html.replace("__LOGO_IMG__", logo_tag(cfg))
    html = html.replace("__FAVICON__", favicon_tag(cfg))
    out = project_path(cfg["dashboard"]["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    log.info("dashboard: %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--open", action="store_true", help="open the page in your browser afterwards")
    args = parser.parse_args()
    cfg = load_config()
    conn = connect_db()
    out = write(cfg, build(cfg, conn))
    conn.close()
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
