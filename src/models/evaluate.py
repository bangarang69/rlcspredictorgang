"""Phase 4: final evaluation on the holdout season (2026), never used for tuning or model choice.

    python -m src.models.evaluate

1. Holdout scores for every saved model (raw and calibrated) plus two naive baselines.
2. A bootstrap confidence interval (resampling whole series) on primary-model vs Elo log loss.
3. Walk-forward inside the holdout: the primary model refit at the start of every month on
   everything before it (how it would run in production).
4. Breakdowns by region, LAN, tier, best-of, stage, lineup source, favourite strength, month.
5. Calibration tables and a reliability chart.

Writes outputs/evaluation_report.md, outputs/evaluation/*.csv, outputs/evaluation/calibration.png,
and the table holdout_predictions in data/rlcs.db.
"""
from __future__ import annotations

import copy
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import connect_db, get_logger, load_config, project_path  # noqa: E402
from src.models.train_models import make_models, with_predictions  # noqa: E402
from src.rating.run_elo import score  # noqa: E402

log = get_logger("evaluate")
EPS = 1e-12
# Chart colours: categorical slots 1-2 of the reference palette (validated for colour-blind separation).
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"


def game_losses(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def load_holdout(conn, seasons) -> pd.DataFrame:
    q = ",".join("?" * len(seasons))
    return pd.read_sql(f"""SELECT f.*, e.region AS event_region, e.split AS event_split
                           FROM features_games f JOIN matches m USING(match_id) JOIN events e USING(event_id)
                           WHERE f.season IN ({q})""", conn, params=seasons)


def load_models(out_dir) -> dict:
    models = {}
    for f in sorted((out_dir / "models").glob("*.pkl")):
        if f.stem == "production":   # trained on the holdout too: never score it on the holdout
            continue
        with open(f, "rb") as fh:
            models[f.stem] = pickle.load(fh)
    return models


def predict(saved: dict, df: pd.DataFrame, calibrated: bool) -> np.ndarray:
    p = saved["model"].predict(df)
    return saved["calibrator"].predict(p) if calibrated and saved["calibrator"] is not None else p


def bootstrap_diff(df, p_new, p_base, n, seed) -> tuple:
    """95% interval of (new - base) game log loss, resampling whole series."""
    d = pd.DataFrame({"m": df["match_id"].to_numpy(),
                      "new": game_losses(p_new, df["a_won"].to_numpy()),
                      "base": game_losses(p_base, df["a_won"].to_numpy())})
    per = d.groupby("m").agg(new=("new", "sum"), base=("base", "sum"), n=("new", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n, len(per)))
    new, base, cnt = per["new"].to_numpy(), per["base"].to_numpy(), per["n"].to_numpy()
    diffs = (new[idx].sum(1) - base[idx].sum(1)) / cnt[idx].sum(1)
    point = (new.sum() - base.sum()) / cnt.sum()
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), float((diffs < 0).mean())


def monthly_refit(cfg, all_rows, holdout, primary) -> np.ndarray:
    """Refit the primary model at the start of each holdout month on everything before it."""
    p = np.full(len(holdout), np.nan)
    months = holdout["date"].str[:7]
    for month in sorted(months.unique()):
        train = all_rows[(all_rows["date"] < f"{month}-01") & (all_rows["date"] >= cfg["models"]["train_start"])]
        model = make_models(cfg, {})[primary] if primary != "lightgbm" else None
        if model is None:   # lightgbm needs its tuned params: reuse the saved model's
            model = copy.deepcopy(load_models(project_path(cfg["paths"]["outputs_dir"]))["lightgbm"]["model"])
        model.fit(train)
        mask = (months == month).to_numpy()
        p[mask] = model.predict(holdout[mask])
    return p


def breakdown(df, preds: dict, cfg) -> pd.DataFrame:
    d = df.copy()
    d["region"] = np.where(d["is_international"] == 1, "International", d["event_region"])
    d["lan"] = np.where(d["is_lan"] == 1, "LAN", "Online")
    d["stage_type"] = np.where(d["is_playoff"] == 1, "Playoffs", "Groups/Swiss")
    d["lineup"] = np.where(d["listed_lineup"] == 1, "Listed roster", "Replay lineup")
    d["best_of_"] = d["best_of"].fillna(0).astype(int).astype(str).replace("0", "unknown")
    d["favourite"] = pd.cut((d["elo_p"] - 0.5).abs(), [0, 0.1, 0.2, 0.3, 0.5], include_lowest=True,
                            labels=["toss-up (<60%)", "60-70%", "70-80%", "80%+"]).astype(str)
    d["month"] = d["date"].str[:7]
    for name, p in preds.items():
        d[f"loss_{name}"] = game_losses(p, d["a_won"].to_numpy())
        d[f"hit_{name}"] = ((p > 0.5) == (d["a_won"] == 1)).astype(float)
    rows = []
    for col, label in (("region", "Region"), ("lan", "LAN"), ("tier", "Tier"), ("best_of_", "Best of"),
                       ("stage_type", "Stage"), ("lineup", "Lineup"), ("favourite", "Elo favourite"),
                       ("month", "Month")):
        for value, g in d.groupby(col):
            row = {"breakdown": label, "group": value, "games": len(g),
                   "small_sample": len(g) < cfg["evaluation"]["min_games_per_group"]}
            for name in preds:
                row[f"log_loss_{name}"] = g[f"loss_{name}"].mean()
                row[f"accuracy_{name}"] = g[f"hit_{name}"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def calibration(p, y, bins) -> pd.DataFrame:
    t = pd.DataFrame({"p": p, "y": y}).dropna()
    t["bin"] = np.minimum((t["p"] * bins).astype(int), bins - 1)
    g = t.groupby("bin").agg(games=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
    g["bin_from"] = g["bin"] / bins
    return g.drop(columns="bin")


def plot_calibration(tables: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor=SURFACE)
    for ax, (title, series) in zip(axes, tables.items()):
        ax.set_facecolor(SURFACE)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)), label="Perfect calibration")
        for (name, t), color in zip(series.items(), (BLUE, ORANGE)):
            ax.plot(t["predicted"], t["actual"], color=color, lw=2, marker="o", ms=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Predicted P(team A wins)", color=MUTED, fontsize=9)
        ax.set_ylabel("Actual share won", color=MUTED, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color="#e4e3df", lw=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("Calibration on the 2026 holdout", color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def md_table(df: pd.DataFrame, floatfmt=".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def main():
    cfg = load_config()
    out_dir = project_path(cfg["paths"]["outputs_dir"])
    ev_dir = out_dir / "evaluation"
    ev_dir.mkdir(parents=True, exist_ok=True)
    holdout_seasons = cfg["elo"]["evaluation"]["holdout_seasons"]
    primary = cfg["models"]["primary_model"]
    conn = connect_db()
    df = load_holdout(conn, holdout_seasons)
    all_rows = pd.read_sql("SELECT * FROM features_games", conn)
    models = load_models(out_dir)
    log.info("Holdout %s: %s games in %s series", holdout_seasons, len(df), df["match_id"].nunique())

    # 1. Overall scores.
    train_rate = all_rows[(~all_rows["season"].isin(holdout_seasons)) &
                          (all_rows["date"] >= cfg["models"]["train_start"])]["a_won"].mean()
    preds = {"coin flip (50%)": np.full(len(df), 0.5), f"base rate (A wins {train_rate:.1%})": np.full(len(df), train_rate)}
    for name, saved in models.items():
        preds[name] = predict(saved, df, calibrated=False)
        if saved["calibrator"] is not None:
            preds[f"{name} + calibration"] = predict(saved, df, calibrated=True)
    preds[f"{primary}, refit monthly"] = monthly_refit(cfg, all_rows, df, primary)
    overall = pd.DataFrame([{"model": n, **score(with_predictions(df, p), holdout_seasons)} for n, p in preds.items()])
    overall = overall[["model", "game_log_loss", "game_brier", "game_accuracy",
                       "series_log_loss", "series_brier", "series_accuracy", "games", "series"]]
    overall.to_csv(ev_dir / "holdout_scores.csv", index=False)
    primary_key = f"{primary} + calibration" if models[primary]["calibrator"] is not None else primary

    # 2. Is the primary model really better than Elo?
    n, seed = cfg["evaluation"]["bootstrap_samples"], cfg["evaluation"]["bootstrap_seed"]
    point, lo, hi, share = bootstrap_diff(df, preds[primary_key], preds["elo"], n, seed)

    # 3-4. Breakdowns (Elo vs primary).
    bd = breakdown(df, {"elo": preds["elo"], "primary": preds[primary_key]}, cfg)
    bd.to_csv(ev_dir / "breakdowns.csv", index=False)

    # 5. Calibration.
    y = df["a_won"].to_numpy()
    first = df["is_first_game"] == 1
    cal_tables = {"Games": {}, "Series": {}}
    for label, key in (("Elo", "elo"), (f"Primary ({primary_key})", primary_key)):
        cal_tables["Games"][label] = calibration(preds[key], y, cfg["evaluation"]["calibration_bins"])
        sp = with_predictions(df, preds[key])
        wins = sp.groupby("match_id")["a_won"].agg(["sum", "size"])
        s = sp[first & sp["p_a_series"].notna()].set_index("match_id").join(wins)
        s = s[s["sum"] * 2 != s["size"]]
        cal_tables["Series"][label] = calibration(s["p_a_series"].to_numpy(), (s["sum"] * 2 > s["size"]).astype(int).to_numpy(),
                                                  cfg["evaluation"]["calibration_bins"])
    pd.concat([t.assign(level=lvl, model=m) for lvl, d in cal_tables.items() for m, t in d.items()]) \
        .to_csv(ev_dir / "calibration.csv", index=False)
    plot_calibration(cal_tables, ev_dir / "calibration.png")

    # Save holdout predictions for Power BI / later phases.
    out = df[["game_id", "match_id", "date", "team_a_id", "team_b_id", "best_of", "a_won"]].copy()
    out["p_a_game_elo"] = preds["elo"]
    out["p_a_game_primary"] = preds[primary_key]
    out["p_a_series_primary"] = with_predictions(df, preds[primary_key])["p_a_series"].to_numpy()
    out.to_sql("holdout_predictions", conn, if_exists="replace", index=False)
    conn.close()

    # Report.
    folds = pd.read_csv(out_dir / "model_validation.csv")
    shown_bd = bd[["breakdown", "group", "games", "log_loss_elo", "log_loss_primary", "accuracy_primary", "small_sample"]].copy()
    shown_bd["primary_minus_elo"] = shown_bd["log_loss_primary"] - shown_bd["log_loss_elo"]
    report = f"""# Evaluation report (Phase 4)

Holdout: season {', '.join(holdout_seasons)}: {len(df):,} games in {df['match_id'].nunique():,} series.
The holdout was not used to tune Elo, choose features or models, or fit calibration.
The primary model (`{primary_key}`) was fixed in config.yaml before this report was first run.

## Holdout scores
Lower log loss / Brier is better. Coin flip log loss = 0.693.

{md_table(overall)}

## Is the primary model better than Elo alone?
Game log loss difference (primary - Elo): **{point:+.4f}**, 95% interval [{lo:+.4f}, {hi:+.4f}]
(bootstrap over series, {n} resamples). The primary model is better in {share:.0%} of resamples.

## Walk-forward validation (Phase 3, earlier seasons)
{md_table(folds[["model", "validate", "calibrated", "game_log_loss", "game_brier", "series_log_loss", "series_accuracy"]])}

## Breakdowns (holdout, game level)
`small_sample` = fewer than {cfg['evaluation']['min_games_per_group']} games: treat with caution.

{md_table(shown_bd)}

## Calibration
![calibration](evaluation/calibration.png)

Tables: `outputs/evaluation/calibration.csv`.
"""
    (out_dir / "evaluation_report.md").write_text(report, encoding="utf-8")
    log.info("Holdout scores:\n%s", overall.round(4).to_string(index=False))
    log.info("Primary - Elo game log loss: %+.4f [%+.4f, %+.4f], better in %.0f%% of resamples", point, lo, hi, share * 100)
    log.info("Report: %s", out_dir / "evaluation_report.md")


if __name__ == "__main__":
    main()
