"""Tune Elo parameters on walk-forward log loss.

    python -m src.rating.tune_elo

Elo is already walk-forward: every game is predicted only from series played before it. So one
pass over history scores a parameter set honestly. We score game log loss on the tune seasons
(never the holdout season) and do coordinate descent over `elo.tuning.search_space`: try every
value of one parameter with the rest fixed, keep the best, move to the next parameter.

Writes outputs/elo_tuning.csv (every trial) and outputs/elo_tuned_params.yaml (best values).
Copy the best values into config.yaml to use them.
"""
from __future__ import annotations

import copy

import pandas as pd
import yaml

from src.common import connect_db, get_logger, load_config, project_path
from src.rating.elo import load_series
from src.rating.run_elo import run_elo, score

log = get_logger("tune_elo")


def set_param(cfg: dict, dotted: str, value):
    """Set e.g. 'tier_k_multiplier.2' inside the elo config (numeric keys become ints)."""
    *path, last = [int(p) if p.isdigit() else p for p in dotted.split(".")]
    node = cfg
    for p in path:
        node = node[p]
    node[last] = value


def get_param(cfg: dict, dotted: str):
    node = cfg
    for p in [int(p) if p.isdigit() else p for p in dotted.split(".")]:
        node = node[p]
    return node


def main():
    cfg = load_config()
    seasons = cfg["elo"]["evaluation"]["tune_seasons"]
    conn = connect_db()
    series = load_series(conn, cfg["elo"]["use_listed_rosters"])
    trials = []

    def evaluate(elo_cfg) -> float:
        c = dict(cfg, elo=elo_cfg)
        _, preds = run_elo(c, series=series, conn=conn)
        m = score(preds, seasons)
        trials.append({**{k: get_param(elo_cfg, k) for k in space}, **m})
        return m["game_log_loss"]

    space = cfg["elo"]["tuning"]["search_space"]
    best_cfg = copy.deepcopy(cfg["elo"])
    best = evaluate(best_cfg)
    log.info("Start: game log loss %.5f", best)
    for rnd in range(cfg["elo"]["tuning"]["rounds"]):
        improved = False
        for name, values in space.items():
            for v in values:
                if v == get_param(best_cfg, name):
                    continue
                trial = copy.deepcopy(best_cfg)
                set_param(trial, name, v)
                loss = evaluate(trial)
                if loss < best - 1e-6:
                    best, best_cfg, improved = loss, trial, True
            log.info("Round %s, %s = %s -> %.5f", rnd + 1, name, get_param(best_cfg, name), best)
        if not improved:
            break
    conn.close()
    out = project_path(cfg["paths"]["outputs_dir"])
    pd.DataFrame(trials).to_csv(out / "elo_tuning.csv", index=False)
    best_values = {k: get_param(best_cfg, k) for k in space}
    (out / "elo_tuned_params.yaml").write_text(yaml.safe_dump({"game_log_loss": round(best, 5), **best_values},
                                                              sort_keys=False), encoding="utf-8")
    log.info("Best game log loss %.5f with %s", best, best_values)


if __name__ == "__main__":
    main()
