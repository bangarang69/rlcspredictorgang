"""The whole pipeline in one command, for a daily scheduled run.

    python -m src.run_all                 # ingest -> build -> Elo -> features -> models -> predict -> Power BI
    python -m src.run_all --skip-ingest   # rebuild everything from the cached data only (no API calls)
    python -m src.run_all --no-publish    # build the page but don't push it to the website (GitHub Actions publishes itself)

If an API is down, the ingest step logs the error and the run continues with cached data, so
the dashboard still refreshes. Any later failure stops the run with a non-zero exit code
(Windows Task Scheduler shows it as "Last Run Result").
"""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
import subprocess
import sys
import time

from src.common import PROJECT_ROOT, get_logger, load_config, project_path

log = get_logger("run_all")


def step(name: str, args: list[str], required: bool = True) -> bool:
    log.info("=== %s ===", name)
    start = time.time()
    result = subprocess.run([sys.executable, "-W", "ignore", "-m", *args], cwd=PROJECT_ROOT)
    ok = result.returncode == 0
    log.info("%s %s in %.0fs", name, "finished" if ok else "FAILED", time.time() - start)
    if not ok and required:
        log.error("Stopping: %s failed (exit code %s). See outputs/logs/pipeline.log", name, result.returncode)
        sys.exit(result.returncode or 1)
    return ok


def has_holdout_predictions() -> bool:
    """True if the database already holds the holdout predictions (written by src.models.evaluate).
    The dashboard's Performance tab is built from them, and a fresh database (e.g. on GitHub Actions,
    where data/rlcs.db is rebuilt from scratch on every run) does not have them."""
    db = project_path(load_config()["paths"]["db"])
    if not db.exists():
        return False
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'holdout_predictions'"
                            ).fetchone() is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-ingest", action="store_true", help="no API calls; use cached data")
    parser.add_argument("--no-details", action="store_true", help="skip the per-replay stats download (off by default in config.yaml)")
    parser.add_argument("--no-publish", action="store_true", help="build the page but don't publish it")
    parser.add_argument("--evaluate", action="store_true", help="also re-run the holdout evaluation report")
    args = parser.parse_args()
    cfg = load_config()["run_all"]
    t0 = time.time()

    if not args.skip_ingest:
        # Optional steps: an API outage should not stop the dashboard refresh.
        step("Liquipedia", ["src.ingest.run_ingest", "--liquipedia"], required=False)
        step("ballchasing replays", ["src.ingest.run_ingest", "--ballchasing"], required=False)
    step("build database", ["src.clean.build_db"])
    if cfg["download_replay_details"] and not (args.skip_ingest or args.no_details):
        # Stats for new replays (needs the DB to know which replays matter), then rebuild to include them.
        if step("ballchasing stats", ["src.ingest.run_ingest", "--details", "--max-calls",
                                      str(cfg["details_max_calls"])], required=False):
            step("rebuild database", ["src.clean.build_db"])
    step("coverage report", ["src.clean.coverage_report"])
    step("Elo ratings", ["src.rating.run_elo"])
    step("features", ["src.features.build_features"])
    step("train models", ["src.models.train_models"])
    if args.evaluate or cfg["evaluate"]:
        step("evaluation", ["src.models.evaluate"])
    elif not has_holdout_predictions():
        # Needed for the dashboard's track record; optional so a failure here still refreshes the page.
        step("evaluation (holdout predictions missing)", ["src.models.evaluate"], required=False)
    step("predict upcoming", ["src.predict"])
    step("bookmaker odds", ["src.odds"], required=False)   # optional: the page simply shows no market odds
    step("Power BI tables", ["src.powerbi"])
    step("team logos", ["src.ingest.logos"], required=False)   # optional: the page shows names without logos
    step("dashboard", ["src.dashboard"])
    step("match window", ["src.match_window", "--write"], required=False)   # tells the server when to refresh
    if load_config()["publish"]["enabled"] and not args.no_publish:
        # Optional: a network or GitHub problem should not fail the run; the page is still built locally.
        step("publish website", ["src.publish"], required=False)
    log.info("Pipeline finished in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
