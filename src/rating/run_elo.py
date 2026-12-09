"""Run the player Elo over all history, score it, and save ratings + predictions to the database.

    python -m src.rating.run_elo

Writes tables elo_predictions (one row per game, pre-series probabilities) and
elo_player_history (one row per player per series) to data/rlcs.db, and prints log loss / Brier.
"""
from __future__ import annotations

import math

import pandas as pd

from src.common import connect_db, get_logger, load_config
from src.rating.elo import EloEngine, load_series, team_home_regions

log = get_logger("elo")
EPS = 1e-12


def season_order(cfg: dict, conn) -> list[str]:
    """Configured seasons plus any newer ones in the data. Names like '2021-22' and '2027' sort correctly."""
    in_data = {r[0] for r in conn.execute("SELECT DISTINCT season FROM events WHERE season IS NOT NULL")}
    return sorted(set(cfg["sources"]["liquipedia"]["seasons"]) | in_data)


def run_elo(cfg: dict, series=None, conn=None, record_history: bool = False):
    """Return (engine, predictions DataFrame). Pass pre-loaded `series` to skip the database read."""
    elo_cfg = cfg["elo"]
    own_conn = conn is None
    conn = conn or connect_db()
    if series is None:
        series = load_series(conn, elo_cfg["use_listed_rosters"])
    engine = EloEngine(elo_cfg, season_order(cfg, conn), team_home_regions(conn))
    if own_conn:
        conn.close()
    engine.record_history = record_history
    preds = pd.DataFrame(engine.run(series))
    return engine, preds


def score(preds: pd.DataFrame, seasons: list[str]) -> dict:
    """Log loss and Brier for games and series in the given seasons."""
    g = preds[preds["season"].isin(seasons)]
    p = g["p_a_game"].clip(EPS, 1 - EPS)
    y = g["a_won"]
    out = {"games": len(g),
           "game_log_loss": float(-(y * p.apply(math.log) + (1 - y) * (1 - p).apply(math.log)).mean()),
           "game_brier": float(((p - y) ** 2).mean()),
           "game_accuracy": float(((p > 0.5) == (y == 1)).mean())}
    # Series: first game row carries the series probability; the result is who won more games.
    wins = g.groupby("match_id").agg(a=("a_won", "sum"), n=("a_won", "size"))
    first = g[(g["is_first_game"] == 1) & g["p_a_series"].notna()].set_index("match_id")
    s = first.join(wins)
    s = s[(s["a"] * 2 != s["n"])]     # drop series whose games we only partly have and are tied
    ys = (s["a"] * 2 > s["n"]).astype(int)
    ps = s["p_a_series"].clip(EPS, 1 - EPS)
    out.update({"series": len(s),
                "series_log_loss": float(-(ys * ps.apply(math.log) + (1 - ys) * (1 - ps).apply(math.log)).mean()),
                "series_brier": float(((ps - ys) ** 2).mean()),
                "series_accuracy": float(((ps > 0.5) == (ys == 1)).mean())})
    return out


def main():
    cfg = load_config()
    conn = connect_db()
    engine, preds = run_elo(cfg, conn=conn, record_history=True)
    ev = cfg["elo"]["evaluation"]
    for name, seasons in (("tune", ev["tune_seasons"]), ("holdout", ev["holdout_seasons"])):
        m = score(preds, seasons)
        log.info("%s seasons %s: %s", name, seasons, {k: round(v, 4) for k, v in m.items()})
    preds.to_sql("elo_predictions", conn, if_exists="replace", index=False)
    pd.DataFrame(engine.history).to_sql("elo_player_history", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_elo_hist_player ON elo_player_history(player_key)")
    conn.commit()
    conn.close()
    log.info("Region offsets: %s", {r: round(v) for r, v in sorted(engine.offsets.items(), key=lambda x: -x[1])})
    log.info("Saved %s game predictions and %s player-series rows", len(preds), len(engine.history))


if __name__ == "__main__":
    main()
