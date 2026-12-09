"""Train and compare the models on walk-forward folds, then fit the final models.

    python -m src.models.train_models

Models (all predict P(team A wins a game); series odds come from the exact best-of formula):
  elo        the Phase 2 Elo probability as-is (baseline)
  elo_platt  logistic regression on the Elo logit only (is Elo just mis-scaled?)
  logistic   logistic regression on all features (median-filled, standardised)
  lightgbm   gradient-boosted trees on all features; settings picked from a small grid

Validation: for each fold, train on seasons up to `train_until`, score the next season.
Calibration: a calibrator is fit on out-of-fold predictions only. Its benefit is measured
honestly by fitting it on fold 1's predictions and scoring fold 2.
The 2026 holdout is never read here.

Outputs: outputs/model_validation.csv, outputs/feature_importance.csv,
outputs/calibration_table.csv, outputs/models/*.pkl
"""
from __future__ import annotations

import itertools
import pickle

import numpy as np
import pandas as pd

from src.common import connect_db, get_logger, load_config, project_path
from src.features.build_features import FEATURES
from src.models.estimators import Calibrator, EloModel, EloPlatt, LightGBM, Logistic
from src.rating.elo import series_win_prob
from src.rating.run_elo import score

log = get_logger("models")
# ---------------- helpers ----------------
def with_predictions(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Shape a frame so run_elo.score() can score it (game + series)."""
    out = df[["match_id", "season", "a_won", "is_first_game", "best_of"]].copy()
    out["p_a_game"] = p
    out["p_a_series"] = [series_win_prob(pp, int(bo)) if bo == bo and bo else np.nan
                         for pp, bo in zip(p, out["best_of"])]
    return out


def season_rank(cfg):
    return {s: i for i, s in enumerate(cfg["sources"]["liquipedia"]["seasons"])}


def split(df, cfg, train_until, validate=None):
    rank = season_rank(cfg)
    train = df[(df["season"].map(rank) <= rank[train_until]) & (df["date"] >= cfg["models"]["train_start"])]
    val = df[df["season"] == validate] if validate else None
    return train, val


def make_models(cfg, lgbm_params):
    return {"elo": EloModel(), "elo_platt": EloPlatt(), "logistic": Logistic(cfg["models"]["logistic"]["C"]),
            "lightgbm": LightGBM(lgbm_params)}


def pick_lightgbm(df, cfg) -> dict:
    """Grid search: mean game log loss over the folds."""
    lg = cfg["models"]["lightgbm"]
    names = list(lg["grid"])
    results = []
    for combo in itertools.product(*lg["grid"].values()):
        params = {**lg["fixed"], **dict(zip(names, combo))}
        losses = []
        for fold in cfg["models"]["folds"]:
            train, val = split(df, cfg, fold["train_until"], fold["validate"])
            p = LightGBM(params).fit(train).predict(val)
            losses.append(score(with_predictions(val, p), [fold["validate"]])["game_log_loss"])
        results.append((float(np.mean(losses)), params))
        log.info("LightGBM %s -> %.5f", dict(zip(names, combo)), np.mean(losses))
    best = min(results, key=lambda r: r[0])
    log.info("Best LightGBM settings: %s", {k: best[1][k] for k in names})
    return best[1]


def main():
    cfg = load_config()
    conn = connect_db()
    df = pd.read_sql("SELECT * FROM features_games", conn)
    conn.close()
    holdout = cfg["elo"]["evaluation"]["holdout_seasons"]
    df = df[~df["season"].isin(holdout)].copy()     # never touch the holdout here
    out_dir = project_path(cfg["paths"]["outputs_dir"])
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    lgbm_params = pick_lightgbm(df, cfg)

    # Walk-forward validation + out-of-fold predictions.
    rows, oof = [], {}
    for fold in cfg["models"]["folds"]:
        train, val = split(df, cfg, fold["train_until"], fold["validate"])
        for name, model in make_models(cfg, lgbm_params).items():
            p = model.fit(train).predict(val)
            oof.setdefault(name, []).append((fold["validate"], val, p))
            rows.append({"model": name, "validate": fold["validate"], "calibrated": "none",
                         **score(with_predictions(val, p), [fold["validate"]])})
    # Honest calibration check: calibrator fit on fold 1's predictions, scored on fold 2.
    method = cfg["models"]["calibration"]
    for name, folds in oof.items():
        (s1, v1, p1), (s2, v2, p2) = folds[0], folds[-1]
        for m in ("sigmoid", "isotonic"):
            cal = Calibrator(m).fit(p1, v1["a_won"].to_numpy())
            rows.append({"model": name, "validate": s2, "calibrated": m,
                         **score(with_predictions(v2, cal.predict(p2)), [s2])})
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "model_validation.csv", index=False)

    # Calibration table for the latest fold (raw predictions).
    s_last, v_last, _ = oof["elo"][-1]
    cal_rows = []
    for name, folds in oof.items():
        _, v, p = folds[-1]
        t = pd.DataFrame({"p": p, "y": v["a_won"].to_numpy()})
        t["bin"] = np.minimum((t["p"] * 10).astype(int), 9) / 10
        for b, g in t.groupby("bin"):
            cal_rows.append({"model": name, "season": s_last, "bin_from": b, "games": len(g),
                             "predicted": g["p"].mean(), "actual": g["y"].mean()})
    pd.DataFrame(cal_rows).to_csv(out_dir / "calibration_table.csv", index=False)

    # Final models: fit through final_train_until; calibrators on all out-of-fold predictions.
    train, _ = split(df, cfg, cfg["models"]["final_train_until"])
    final = {}
    for name, model in make_models(cfg, lgbm_params).items():
        model.fit(train)
        p_all = np.concatenate([p for _, _, p in oof[name]])
        y_all = np.concatenate([v["a_won"].to_numpy() for _, v, _ in oof[name]])
        calibrator = Calibrator(method).fit(p_all, y_all) if method != "none" else None
        final[name] = {"model": model, "calibrator": calibrator,
                       "features": FEATURES, "trained_through": cfg["models"]["final_train_until"]}
        with open(out_dir / "models" / f"{name}.pkl", "wb") as f:
            pickle.dump(final[name], f)
    # Production model (used by predict.py): the primary model refit on ALL seasons, holdout included.
    # The holdout has done its job (Phase 4); predictions for new matches should use every result.
    primary = cfg["models"]["primary_model"]
    everything = pd.read_sql("SELECT * FROM features_games", connect_db())
    everything = everything[everything["date"] >= cfg["models"]["train_start"]]
    prod = make_models(cfg, lgbm_params)[primary].fit(everything)
    with open(out_dir / "models" / "production.pkl", "wb") as f:
        pickle.dump({**final[primary], "model": prod, "name": primary,
                     "trained_through": everything["date"].max()}, f)

    imp = pd.DataFrame({"feature": FEATURES,
                        "lightgbm_gain": final["lightgbm"]["model"].m.booster_.feature_importance("gain"),
                        "logistic_coef": final["logistic"]["model"].m[-1].coef_[0][:len(FEATURES)]})
    imp.sort_values("lightgbm_gain", ascending=False).to_csv(out_dir / "feature_importance.csv", index=False)

    show = results[["model", "validate", "calibrated", "game_log_loss", "game_brier", "game_accuracy",
                    "series_log_loss", "series_accuracy"]]
    log.info("Validation results:\n%s", show.round(4).to_string(index=False))
    log.info("Final models saved to %s", out_dir / "models")


if __name__ == "__main__":
    main()
