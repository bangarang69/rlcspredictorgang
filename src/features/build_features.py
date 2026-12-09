"""Point-in-time features: one row per game, using only what was known before its series started.

    python -m src.features.build_features

Series are walked in the same order as the Elo. For each series we first read the state
(features), then add that series' results to the state. So a series can never see itself or
anything after it. Every game of a series shares the same pre-series features.

Saves the table `features_games` to data/rlcs.db.
Note: features use the lineup that actually played game 1 (for history this is the real lineup;
for upcoming matches, predict.py uses the expected lineup).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from src.common import connect_db, get_logger, load_config
from src.rating.run_elo import run_elo

log = get_logger("features")

# Model inputs. Mostly "A minus B" differences, so the model sees who is stronger at a glance.
FEATURES = [
    "elo_p", "elo_diff", "min_strength_diff", "max_strength_diff", "strength_spread_diff",
    "experience_diff", "a_provisional", "b_provisional", "a_new_players", "b_new_players",
    "cross_region", "form_win_diff", "form_goal_diff", "momentum_diff", "player_form_diff",
    "a_trio_games", "b_trio_games", "a_rest_days", "b_rest_days", "h2h_share", "h2h_games",
    "is_lan", "tier", "is_international", "best_of", "is_playoff", "listed_lineup",
]


def load_context(conn) -> pd.DataFrame:
    return pd.read_sql("""SELECT m.match_id, e.tier, e.is_lan, e.is_international,
                                 COALESCE(m.stage, '') || ' ' || COALESCE(m.round, '') AS stage_text
                          FROM matches m JOIN events e USING(event_id)""", conn)


def load_player_scores(conn, score_seconds: float) -> pd.DataFrame:
    """In-game score per player per game, scaled to `score_seconds` of play."""
    return pd.read_sql(f"""SELECT gp.game_id, COALESCE(p.liquipedia_name, gp.player_id) AS player_key,
                                  gp.score * {score_seconds} / MAX(gp.play_seconds, 60) AS score_norm
                           FROM game_players gp JOIN players p USING(player_id)
                           WHERE gp.score IS NOT NULL""", conn)


def compute_features(preds: pd.DataFrame, context: pd.DataFrame, player_scores: pd.DataFrame,
                     fcfg: dict) -> pd.DataFrame:
    """preds: Elo prediction rows in processing (date) order. Returns preds + feature columns."""
    ctx = context.set_index("match_id").to_dict("index")
    scores_by_game = defaultdict(list)
    for gid, key, sc in player_scores.itertuples(index=False):
        scores_by_game[gid].append((key, sc))
    playoff_words = [w.lower() for w in fcfg["playoff_words"]]

    team_form = defaultdict(lambda: deque(maxlen=fcfg["form_games"]))       # team -> (won, goal diff)
    team_strengths = defaultdict(list)                                       # team -> strength per series
    trio_games = Counter()                                                   # (team, players) -> games
    last_seen = {}                                                           # team -> date
    h2h = defaultdict(list)                                                  # (team, team) sorted -> (date, winner)
    player_form = defaultdict(lambda: deque(maxlen=fcfg["player_form_games"]))

    def form(team):
        f = team_form[team]
        if not f:
            return np.nan, np.nan
        return sum(w for w, _ in f) / len(f), sum(gd for _, gd in f) / len(f)

    def lineup_form(players: str):
        vals = [np.mean(player_form[k]) for k in players.split("|") if len(player_form[k]) >= 3]
        return np.mean(vals) if vals else np.nan

    out = []
    for match_id, rows in preds.groupby("match_id", sort=False):
        first = rows.iloc[0]
        date = pd.Timestamp(first["date"]).tz_localize(None)
        ta, tb = first["team_a_id"], first["team_b_id"]
        c = ctx.get(match_id, {})
        fa, fb = form(ta), form(tb)
        k = fcfg["momentum_series"]
        mom = [first[f"team_{s}_strength"] - team_strengths[t][-k] if len(team_strengths[t]) >= k else np.nan
               for s, t in (("a", ta), ("b", tb))]
        pair = tuple(sorted((ta, tb)))
        recent = [w for d, w in h2h[pair] if (date - d).days <= fcfg["h2h_days"]]
        rest = [min((date - last_seen[t]).days, fcfg["rest_days_cap"]) if t in last_seen else fcfg["rest_days_cap"]
                for t in (ta, tb)]
        feats = {
            "elo_p": first["p_a_game"],
            "elo_diff": first["team_a_strength"] - first["team_b_strength"],
            "min_strength_diff": first["a_min_strength"] - first["b_min_strength"],
            "max_strength_diff": first["a_max_strength"] - first["b_max_strength"],
            "strength_spread_diff": (first["a_max_strength"] - first["a_min_strength"])
                                    - (first["b_max_strength"] - first["b_min_strength"]),
            "experience_diff": math.log1p(first["a_mean_games"]) - math.log1p(first["b_mean_games"]),
            "a_provisional": first["a_provisional"], "b_provisional": first["b_provisional"],
            "a_new_players": first["a_new_players"], "b_new_players": first["b_new_players"],
            "cross_region": int(first["a_region"] != first["b_region"]),
            "form_win_diff": fa[0] - fb[0], "form_goal_diff": fa[1] - fb[1],
            "momentum_diff": mom[0] - mom[1],
            "player_form_diff": lineup_form(first["a_players"]) - lineup_form(first["b_players"]),
            "a_trio_games": math.log1p(trio_games[(ta, first["a_players"])]),
            "b_trio_games": math.log1p(trio_games[(tb, first["b_players"])]),
            "a_rest_days": rest[0], "b_rest_days": rest[1],
            "h2h_share": (sum(w == ta for w in recent) / len(recent)) if recent else np.nan,
            "h2h_games": len(recent),
            "is_lan": c.get("is_lan"), "tier": c.get("tier"), "is_international": c.get("is_international"),
            "best_of": first["best_of"],
            "is_playoff": int(any(w in (c.get("stage_text") or "").lower() for w in playoff_words)),
            "listed_lineup": int(first["lineup_source"] == "liquipedia_roster"),
        }
        for _, r in rows.iterrows():
            out.append({**r.to_dict(), **feats})
        # ---- now add this series to the state (upcoming matches have no result: nothing to add) ----
        if pd.isna(first["a_won"]):
            continue
        team_strengths[ta].append(first["team_a_strength"])
        team_strengths[tb].append(first["team_b_strength"])
        for _, r in rows.iterrows():
            gd = r["a_goals"] - r["b_goals"]
            team_form[ta].append((r["a_won"], gd))
            team_form[tb].append((1 - r["a_won"], -gd))
            trio_games[(ta, r["a_players"])] += 1
            trio_games[(tb, r["b_players"])] += 1
            h2h[pair].append((date, ta if r["a_won"] else tb))
            for key, sc in scores_by_game.get(r["game_id"], []):
                player_form[key].append(sc)
        last_seen[ta] = last_seen[tb] = date
    return pd.DataFrame(out)


def build_features(cfg: dict, conn) -> pd.DataFrame:
    _, preds = run_elo(cfg, conn=conn)
    return compute_features(preds, load_context(conn),
                            load_player_scores(conn, cfg["features"]["score_per_seconds"]), cfg["features"])


def main():
    cfg = load_config()
    conn = connect_db()
    df = build_features(cfg, conn)
    df.to_sql("features_games", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    log.info("features_games: %s rows, %s series; missing share per feature: %s", len(df), df["match_id"].nunique(),
             {f: round(df[f].isna().mean(), 2) for f in FEATURES if df[f].isna().any()})


if __name__ == "__main__":
    main()
