"""Command-line entry point for data ingestion.

Examples (run from the project root):
    python -m src.ingest.run_ingest --liquipedia
    python -m src.ingest.run_ingest --ballchasing
    python -m src.ingest.run_ingest --details              # full per-game stats, slow, resumable
    python -m src.ingest.run_ingest --details --max-calls 500
"""
import argparse
import sys

from src.common import connect_db, get_logger, load_config, project_path

log = get_logger("ingest")


def replay_ids_for_details() -> list[str]:
    """Replays worth full stats: the ballchasing games in rlcs.db (3v3, kept events), newest first.
    Falls back to every replay in an RLCS series group if the database hasn't been built yet."""
    db = project_path(load_config()["paths"]["db"])
    if db.exists():
        conn = connect_db()
        ids = [r[0] for r in conn.execute("SELECT game_id FROM games WHERE source = 'ballchasing' ORDER BY date DESC")]
        conn.close()
        return ids
    from src.ingest.ballchasing import rlcs_series_replay_ids
    return rlcs_series_replay_ids(project_path(load_config()["paths"]["raw_dir"]) / "ballchasing")


def main():
    parser = argparse.ArgumentParser(description="Pull RLCS data into data/raw/")
    parser.add_argument("--liquipedia", action="store_true", help="events, matches, rosters, team names")
    parser.add_argument("--ballchasing", action="store_true", help="group tree + replay summaries")
    parser.add_argument("--details", action="store_true", help="full per-replay stats (slow)")
    parser.add_argument("--max-calls", type=int, default=None, help="cap on detail calls this run")
    args = parser.parse_args()
    if not (args.liquipedia or args.ballchasing or args.details):
        parser.error("choose at least one of --liquipedia, --ballchasing, --details")

    failed = False
    if args.liquipedia:
        from src.ingest.http_client import RateLimited
        from src.ingest.liquipedia import Liquipedia
        try:
            Liquipedia().run()
        except RateLimited as e:
            log.error("Liquipedia is rate-limiting this machine (%s); stopped, cached data is kept. "
                      "The next run will try again.", e)
            failed = True
    if args.ballchasing or args.details:
        from src.ingest.ballchasing import Ballchasing
        bc = Ballchasing()
        if args.ballchasing:
            bc.walk_trees()
            bc.list_replays(start=load_config()["sources"]["ballchasing"]["list_uploads_from"])
            bc.fill_series_gaps()
        if args.details:
            bc.fetch_details(replay_ids_for_details(), max_calls=args.max_calls)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
