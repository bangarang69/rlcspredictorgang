"""Pre-match predictions.

    python -m src.predict                                   # every upcoming match on Liquipedia
    python -m src.predict --team-a "Karmine Corp" --team-b "Team Vitality" --best-of 7 --lan

Upcoming matches come from the `upcoming_matches` table (built from Liquipedia). Each team's
expected lineup is its listed starting 3 for that event, else the 3 who played its latest game.
Ratings and features are computed exactly as in training, from all results so far; the
production model (outputs/models/production.pkl) turns them into P(team A wins a game), and the
exact best-of formula turns that into P(team A wins the series).
"""
from __future__ import annotations

import argparse
import copy
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from src.common import connect_db, get_logger, load_config, project_path
from src.features.build_features import compute_features, load_context, load_player_scores
from src.rating.elo import Game, Series, series_win_prob
from src.rating.run_elo import run_elo

log = get_logger("predict")


# ---------------- lookups ----------------
def find_team(conn, text: str) -> str:
    """Team id from a name, Liquipedia page, code or ballchasing name (case-insensitive)."""
    t = text.strip().lower()
    rows = conn.execute("""SELECT team_id FROM teams WHERE lower(team_id) = ? OR lower(name) = ?
                           UNION SELECT team_id FROM team_aliases WHERE lower(alias) = ?""", (t, t, t)).fetchall()
    if len({r[0] for r in rows}) == 1:
        return rows[0][0]
    like = conn.execute("SELECT team_id FROM teams WHERE lower(team_id) LIKE ? ORDER BY last_seen DESC",
                        (f"%{t}%",)).fetchall()
    if len(like) == 1:
        return like[0][0]
    options = [r[0] for r in (rows or like)][:8]
    raise SystemExit(f"Team '{text}' is ambiguous or unknown. Did you mean one of: {options}?" if options
                     else f"Team '{text}' not found.")


def player_keys(conn) -> dict:
    return dict(conn.execute("SELECT player_id, COALESCE(liquipedia_name, player_id) FROM players"))


def latest_lineup(conn, team_id: str) -> list[str] | None:
    row = conn.execute("""SELECT r.player1_id, r.player2_id, r.player3_id FROM rosters r JOIN games g USING(game_id)
                          WHERE r.team_id = ? AND r.player3_id IS NOT NULL
                          ORDER BY g.date DESC, r.lineup_source = 'replay' DESC LIMIT 1""", (team_id,)).fetchone()
    return list(row) if row else None


def expected_lineup(conn, event_id: str | None, team_id: str) -> tuple[list[str] | None, str]:
    if event_id:
        row = conn.execute("SELECT player1_id, player2_id, player3_id FROM listed_lineups WHERE event_id = ? AND team_id = ?",
                           (event_id, team_id)).fetchone()
        if row:
            return list(row), "listed for event"
    lineup = latest_lineup(conn, team_id)
    return lineup, "latest game" if lineup else "unknown"


# ---------------- prediction ----------------
def predict_matches(cfg: dict, conn, matches: pd.DataFrame) -> pd.DataFrame:
    """matches: match_id, event_id, date, team_a_id, team_b_id, best_of, season, tier, is_lan,
    is_international, event_region, stage_text. Returns one row per predictable match."""
    if matches.empty:
        return pd.DataFrame()
    engine, history = run_elo(cfg, conn=conn)
    keys = player_keys(conn)
    rows, ctx_rows, skipped = [], [], []
    for m in matches.itertuples(index=False):
        lineups, sources = [], []
        for team in (m.team_a_id, m.team_b_id):
            ids, source = expected_lineup(conn, m.event_id, team)
            lineups.append([keys.get(i, i) for i in ids] if ids else None)
            sources.append(source)
        if not all(l and len(set(l)) == 3 for l in lineups):
            skipped.append((m.match_id, sources))
            continue
        s = Series(m.match_id, pd.Timestamp(m.date).tz_localize(None).to_pydatetime(), m.season, int(m.tier),
                   bool(m.is_lan), None if m.is_international else m.event_region,
                   int(m.best_of) if m.best_of == m.best_of and m.best_of else None, m.team_a_id, m.team_b_id)
        s.games = [Game(f"{m.match_id}#next", 0, 0, False, lineups[0], lineups[1], "expected")]
        row = copy.deepcopy(engine).process_series(s)[0]   # a throw-away copy: real ratings are untouched
        row.update(a_won=np.nan, a_goals=np.nan, b_goals=np.nan, lineup_a_source=sources[0], lineup_b_source=sources[1])
        rows.append(row)
        ctx_rows.append({"match_id": m.match_id, "tier": m.tier, "is_lan": int(m.is_lan),
                         "is_international": int(m.is_international), "stage_text": m.stage_text or ""})
    for match_id, sources in skipped:
        log.warning("No usable lineup for %s (team A: %s, team B: %s): skipped", match_id, *sources)
    if not rows:
        return pd.DataFrame()
    upcoming = pd.DataFrame(rows)
    feats = compute_features(pd.concat([history, upcoming], ignore_index=True),
                             pd.concat([load_context(conn), pd.DataFrame(ctx_rows)], ignore_index=True),
                             load_player_scores(conn, cfg["features"]["score_per_seconds"]), cfg["features"])
    feats = feats[feats["a_won"].isna()].copy()

    with open(project_path(cfg["paths"]["outputs_dir"]) / "models" / "production.pkl", "rb") as f:
        prod = pickle.load(f)
    p = prod["model"].predict(feats)
    if prod["calibrator"] is not None:
        p = prod["calibrator"].predict(p)
    best_of = feats["best_of"].fillna(cfg["predict"]["default_best_of"]).astype(int)
    out = feats[["match_id", "date", "team_a_id", "team_b_id", "a_players", "b_players",
                 "lineup_a_source", "lineup_b_source", "team_a_strength", "team_b_strength"]].copy()
    out["best_of"] = best_of.to_numpy()
    out["p_a_game"] = p
    out["p_a_series"] = [series_win_prob(pp, bo) for pp, bo in zip(p, best_of)]
    out["p_a_game_elo"] = feats["elo_p"].to_numpy()
    out["model"] = prod["name"]
    out["model_trained_through"] = prod["trained_through"]
    out["predicted_at"] = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    return out.reset_index(drop=True)


def upcoming_from_db(conn) -> pd.DataFrame:
    return pd.read_sql("""SELECT u.match_id, u.event_id, u.date, u.team_a_id, u.team_b_id, u.best_of,
                                 e.season, e.tier, e.is_lan, e.is_international, e.region AS event_region,
                                 COALESCE(u.stage, '') || ' ' || COALESCE(u.round, '') AS stage_text
                          FROM upcoming_matches u JOIN events e USING(event_id) ORDER BY u.date""", conn)


def adhoc_match(cfg, conn, args) -> pd.DataFrame:
    ta, tb = find_team(conn, args.team_a), find_team(conn, args.team_b)
    regions = dict(conn.execute("SELECT team_id, region FROM teams WHERE team_id IN (?, ?)", (ta, tb)))
    intl = args.international or args.lan or regions.get(ta) != regions.get(tb)
    season = conn.execute("SELECT MAX(season) FROM events").fetchone()[0]
    return pd.DataFrame([{"match_id": f"adhoc:{ta} vs {tb}", "event_id": None,
                          "date": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "team_a_id": ta, "team_b_id": tb,
                          "best_of": args.best_of, "season": season, "tier": cfg["predict"]["default_tier"],
                          "is_lan": int(args.lan), "is_international": int(intl),
                          "event_region": None if intl else regions.get(ta),
                          "stage_text": "Playoffs" if args.playoff else ""}])


def predict_adhoc(cfg, conn, args) -> pd.DataFrame:
    """On-demand matchup. The model learned that Liquipedia's first-listed team (usually the higher
    seed) wins more often; here the order is arbitrary, so predict both orders and average."""
    m = adhoc_match(cfg, conn, args)
    flipped = m.assign(team_a_id=m["team_b_id"], team_b_id=m["team_a_id"], match_id=m["match_id"] + " (flipped)")
    ab, ba = predict_matches(cfg, conn, m), predict_matches(cfg, conn, flipped)
    if ab.empty or ba.empty:
        raise SystemExit("No usable lineup for one of the teams.")
    out = ab.copy()
    out["p_a_game"] = (ab["p_a_game"] + 1 - ba["p_a_game"].to_numpy()) / 2
    out["p_a_series"] = (ab["p_a_series"] + 1 - ba["p_a_series"].to_numpy()) / 2
    return out


FLAGS = ("is_lan", "is_international", "is_playoff")


def matchup_table(cfg: dict, conn, team_ids: list[str]) -> dict | None:
    """Per-game logits for every ordered pair of `team_ids` (today's ratings, each team's latest lineup),
    so the dashboard can predict any matchup without running Python. Uses exactly the features and model
    of predict_matches. The model is linear (logistic + sigmoid calibration), so the match settings
    (LAN, international, playoff, best-of) add fixed amounts to the logit: one slope each, measured here.
    Returns None for a non-linear primary model (LightGBM or isotonic calibration)."""
    from src.models.estimators import Logistic, logit
    from src.rating.elo import expected_score
    with open(project_path(cfg["paths"]["outputs_dir"]) / "models" / "production.pkl", "rb") as f:
        prod = pickle.load(f)
    cal = prod["calibrator"]
    if not isinstance(prod["model"], Logistic) or (cal is not None and cal.method != "sigmoid"):
        log.warning("Matchup predictor needs the logistic model with sigmoid calibration; skipped")
        return None

    engine, history = run_elo(cfg, conn=conn)
    e = copy.deepcopy(engine)                       # throw-away copy: real ratings are untouched
    keys = player_keys(conn)
    now = datetime.utcnow().replace(microsecond=0)
    season = conn.execute("SELECT MAX(season) FROM events").fetchone()[0]
    tier, best_of = cfg["predict"]["default_tier"], cfg["predict"]["default_best_of"]
    lineups = {}
    for t in team_ids:
        ids = latest_lineup(conn, t)
        ks = [keys.get(i, i) for i in ids] if ids else []
        if len(set(ks)) == 3:
            lineups[t] = ks
    dummy = Series("matchup", now, season, tier, False, None, best_of, None, None)
    prepared = set()
    for t, ks in lineups.items():                   # decay to today, as for any match played now
        for k in ks:
            if k not in prepared:
                e._prepare_player(k, dummy, t, ks)
                prepared.add(k)
    snap = {k: e.strength(k) for ks in lineups.values() for k in ks}
    side = {t: (sum(snap[k] for k in ks) / 3, e._lineup_detail("x", ks, snap)) for t, ks in lineups.items()}

    teams = list(lineups)
    rows, ctx = [], []
    for a in teams:
        for b in teams:
            if a == b:
                continue
            (ra, da), (rb, db) = side[a], side[b]
            mid = f"matchup:{a}|{b}"
            rows.append({"game_id": mid + "#1", "match_id": mid, "date": now.isoformat() + "Z", "season": season,
                         "team_a_id": a, "team_b_id": b, "team_a_strength": round(ra, 1), "team_b_strength": round(rb, 1),
                         "p_a_game": expected_score(ra - rb, cfg["elo"]["scale"]), "p_a_series": None, "best_of": best_of,
                         "a_won": np.nan, "a_goals": np.nan, "b_goals": np.nan, "lineup_source": "expected",
                         "is_first_game": 1, **{"a" + k[1:]: v for k, v in da.items()},
                         **{"b" + k[1:]: v for k, v in db.items()}})
            ctx.append({"match_id": mid, "tier": tier, "is_lan": 0, "is_international": 0, "stage_text": ""})
    feats = compute_features(pd.concat([history, pd.DataFrame(rows)], ignore_index=True),
                             pd.concat([load_context(conn), pd.DataFrame(ctx)], ignore_index=True),
                             load_player_scores(conn, cfg["features"]["score_per_seconds"]), cfg["features"])
    feats = feats[feats["a_won"].isna()].reset_index(drop=True)
    z = logit(prod["model"].predict(feats))

    def slope(col, delta):
        moved = feats.assign(**{col: feats[col] + delta})
        d = logit(prod["model"].predict(moved)) - z
        assert np.allclose(d, d[0], atol=1e-6), f"model is not linear in {col}"
        return float(d[0]) / delta
    slopes = {c: slope(c, 1) for c in FLAGS}
    slopes["best_of"] = slope("best_of", 2)

    idx = {t: i for i, t in enumerate(teams)}
    matrix = [[None] * len(teams) for _ in teams]
    for a, b, v in zip(feats["team_a_id"], feats["team_b_id"], z):
        matrix[idx[a]][idx[b]] = round(float(v), 4)
    a_cal, b_cal = (float(cal.m.coef_[0][0]), float(cal.m.intercept_[0])) if cal is not None else (1.0, 0.0)
    home = dict(conn.execute("SELECT team_id, region FROM teams"))     # same region source as adhoc_match
    return {"teams": teams, "logits": matrix, "slopes": slopes, "base_best_of": best_of,
            "calibration": [a_cal, b_cal], "lineups": lineups,
            "strength": {t: round(side[t][0], 1) for t in teams},
            "region": {t: home.get(t) or side[t][1]["x_region"] for t in teams}, "as_of": now.isoformat() + "Z"}


def matchup_probability(table: dict, a: str, b: str, best_of: int, lan=False, international=None, playoff=False):
    """What the dashboard computes from matchup_table: P(a wins a game) and P(a wins the series), both team
    orders averaged as in predict_adhoc. international=None means: LAN or teams from different regions."""
    if international is None:
        international = table["region"][a] != table["region"][b]
    international = international or lan
    s = table["slopes"]
    shift = (s["is_lan"] * lan + s["is_international"] * international + s["is_playoff"] * playoff
             + s["best_of"] * (best_of - table["base_best_of"]))
    i, j = table["teams"].index(a), table["teams"].index(b)
    ca, cb = table["calibration"]
    p_ab = 1 / (1 + np.exp(-(ca * (table["logits"][i][j] + shift) + cb)))
    p_ba = 1 / (1 + np.exp(-(ca * (table["logits"][j][i] + shift) + cb)))
    return (p_ab + 1 - p_ba) / 2, (series_win_prob(p_ab, best_of) + 1 - series_win_prob(p_ba, best_of)) / 2


def describe(conn, pred: pd.DataFrame) -> str:
    names = dict(conn.execute("SELECT COALESCE(liquipedia_name, player_id), name FROM players"))
    lines = []
    for r in pred.itertuples(index=False):
        a = ", ".join(names.get(k, k.replace("lp:", "")) for k in r.a_players.split("|"))
        b = ", ".join(names.get(k, k.replace("lp:", "")) for k in r.b_players.split("|"))
        lines.append(f"{r.date[:16]}  {r.team_a_id} ({a}) vs {r.team_b_id} ({b}), Bo{r.best_of}\n"
                     f"    series: {r.team_a_id} {r.p_a_series:.1%} - {1 - r.p_a_series:.1%} {r.team_b_id}"
                     f"   | per game: {r.p_a_game:.1%} (Elo alone {r.p_a_game_elo:.1%})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team-a")
    parser.add_argument("--team-b")
    parser.add_argument("--best-of", type=int, default=load_config()["predict"]["default_best_of"])
    parser.add_argument("--lan", action="store_true", help="LAN event (implies international)")
    parser.add_argument("--international", action="store_true")
    parser.add_argument("--playoff", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    conn = connect_db()
    if args.team_a or args.team_b:
        if not (args.team_a and args.team_b):
            parser.error("give both --team-a and --team-b")
        print(describe(conn, predict_adhoc(cfg, conn, args)))
    else:
        from src.powerbi import write_predictions  # noqa: E402
        pred = predict_matches(cfg, conn, upcoming_from_db(conn))
        write_predictions(cfg, conn, pred)
        print(describe(conn, pred) if len(pred) else "No upcoming matches with known teams on Liquipedia right now.")
    conn.close()


if __name__ == "__main__":
    main()
