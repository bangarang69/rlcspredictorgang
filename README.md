# RLCS Match Outcome Predictor

Predicts pre-match win probabilities for professional Rocket League (RLCS) games and series,
using a player-based Elo system plus a gradient-boosted model. Outputs feed Power BI.

## Data sources
- **Liquipedia** (https://liquipedia.net/rocketleague): events, tiers, LAN/online, dates, prize pools,
  series and per-game scores, overtime, maps, forfeits, rosters. Content is CC-BY-SA 3.0, so credit
  Liquipedia in any dashboard you share.
- **ballchasing.com**: replays uploaded by "RLCS Referee", giving who actually played each game and
  per-player stats. Requires an API key.
- (Octane.gg, the original plan, went offline: its domain lapsed.)

## Setup (Windows, PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then open .env and paste your ballchasing key
```
Optionally add contact info (a repo URL or email) to `sources.liquipedia.user_agent` in
`config.yaml`; Liquipedia's API terms ask clients to identify themselves.

## Phase 1: data pipeline
Run from the project root (PowerShell or any terminal), in this order:
```powershell
python -m src.ingest.run_ingest --liquipedia     # events, matches, rosters (~40 min first time, then minutes)
python -m src.ingest.run_ingest --ballchasing    # replay folders + summaries (~8 h first time on a free key)
python -m src.clean.build_db                     # builds data/rlcs.db from the cache (~1 min)
python -m src.clean.coverage_report              # outputs/coverage_report.md + data_issues.csv
python -m src.ingest.run_ingest --details        # full per-player stats (~33 h first time, resumable)
python -m pytest                                 # tests
```
Everything downloaded is cached in `data/raw/`, so re-runs only fetch what is new. If a run is
interrupted, just run it again. `data/rlcs.db` is always rebuilt from the cache, so it is safe to delete.

Logs: `outputs/logs/pipeline.log`. Flagged cases to review: `outputs/data_issues.csv`.

### How the sources are joined
- Liquipedia is the backbone: events (tier, LAN, region, dates, prize pool), series results and forfeits.
- Each Liquipedia series is tied to its ballchasing replays (who actually played, goals, map, OT, stats):
  1. by the `ballchasing=` link on the Liquipedia match (2024 onward), if the teams or scores agree;
  2. else by date (±1 day) and identical game scores;
  3. else by date and both team names / rosters, with compatible scores.
- Games without a replay keep Liquipedia's result but have no lineup (`games.source = 'liquipedia'`).
- Anything ambiguous goes to the `data_issues` table instead of being guessed.

### API quirks found (so nobody re-discovers them)
- Octane.gg is gone (domain lapsed).
- ballchasing `/replays`: `sort-by` must be `created` (docs say `upload-date`); `created-before` is ignored;
  `group=` only returns replays directly in that folder, not sub-folders.
- Some ballchasing folders hold a whole round; some games are split over several replays after a crash.

## Phase 2: player Elo
```powershell
python -m src.rating.run_elo      # rates every series in date order, writes elo_predictions + elo_player_history
python -m src.rating.tune_elo     # optional: re-tune parameters (~1 min); results in outputs/elo_tuning.csv
```
- Each player has a within-region rating; strength = rating + region offset; a team = average of its 3 players.
- Before each series ratings are frozen and every game is predicted from that snapshot; updates apply after
  the series. Series probability is computed exactly from the game probability and best-of.
- Updates are zero-sum, scaled by margin of victory (OT counts less, big favourite wins count less),
  tier and LAN. New players start below average and move faster for their first games.
- Cross-region games move region offsets too. Ratings regress toward average each new season and after long breaks.
- Games without a replay use the team's Liquipedia-listed starting 3 (`rosters.lineup_source = 'liquipedia_roster'`).
- All parameters live under `elo:` in config.yaml; tuning scores 2022-23 to 2025 only. 2026 is the untouched holdout.

## Phase 3: features and models
```powershell
python -m src.features.build_features   # point-in-time features -> features_games table (~5 s)
python -m src.models.train_models       # walk-forward validation + final models (~30 s)
```
- Features (one row per game, all from before the series started): Elo strengths and spread, player experience,
  new/provisional players, cross-region, team form (last 10 games), momentum, player in-game score form,
  how long the trio has played together, rest days, head-to-head, LAN/tier/international/best-of/playoff,
  and whether the lineup came from Liquipedia's listed roster.
- Models: Elo as-is, Elo rescaled (Platt), logistic regression, LightGBM. Folds: train up to 2022-23 -> score 2024,
  train up to 2024 -> score 2025. Calibration (sigmoid) is fit on out-of-fold predictions only. 2026 is never read.
- Results: outputs/model_validation.csv, feature_importance.csv, calibration_table.csv; models in outputs/models/.
- macOS only: LightGBM needs `brew install libomp`. Windows needs nothing extra.

## Phase 4: evaluation
```powershell
python -m src.models.evaluate    # scores the 2026 holdout -> outputs/evaluation_report.md
```
- The primary model is fixed in config.yaml (`models.primary_model`) before the holdout is scored; don't change it
  after looking at the holdout.
- The report has holdout scores for every model and two naive baselines, a bootstrap interval on the primary
  model's gain over Elo, a monthly-refit walk-forward run, breakdowns (region, LAN, tier, best-of, stage,
  lineup source, favourite strength, month) and calibration charts (outputs/evaluation/).
- Note for Excel/Power BI CSV imports: region code `NA` (North America) can be read as "missing"; set the
  column type to text.

## Phase 5: predictions, daily run, Power BI
```powershell
python -m src.run_all                  # everything: ingest -> database -> Elo -> features -> models -> predictions -> Power BI
python -m src.run_all --skip-ingest    # same, from cached data only (no API calls)
python -m src.predict                  # predict every upcoming Liquipedia match
python -m src.predict --team-a "Karmine Corp" --team-b "Team Vitality" --best-of 7 --lan   # any matchup, now
```
- **Upcoming matches** come from Liquipedia (scheduled, both teams known). Lineups: the team's listed starting 3
  for that event, else whoever played its latest game. Between seasons there are none; a new season (e.g. 2027)
  is discovered automatically. The log then asks you to add that season's ballchasing group id to
  `sources.ballchasing.rlcs_season_groups` in config.yaml (find it on ballchasing.com under the "RLCS Referee" uploader).
- **On-demand matchups** average both team orders. The model learned that Liquipedia's first-listed team
  (usually the higher seed) wins more, which shouldn't apply when you pick the order yourself.
- The **production model** (`outputs/models/production.pkl`) is the primary model refit on every season, retrained each run.
- If Liquipedia or ballchasing is down, `run_all` logs it and continues with cached data.

### Daily run on macOS (launchd)
```bash
python -m src.schedule_mac install    # every day at schedule.daily_time in config.yaml (default 07:00)
python -m src.schedule_mac status     # last exit code 0 = the last run worked
python -m src.schedule_mac run-now    # run it immediately
python -m src.schedule_mac uninstall
```
If the Mac is asleep at that time the run starts when it wakes; if it's shut down that day is skipped.
The Mac is kept awake until the run ends (closing a laptop lid still sleeps it).
Output: `outputs/logs/launchd.out` and `outputs/logs/pipeline.log`. Re-run `install` after moving the folder or changing the time.

### Dashboard (any OS, no Power BI needed)
`run_all` ends by writing **`outputs/dashboard.html`**: one self-contained page (about 3 MB) that opens in any
browser, offline. Reload it after a run to see new numbers. The header logo is `assets/logo.png` for the dark theme and `assets/logo-light.png` (outlined) for the light theme (`dashboard.logo` / `dashboard.logo_light` in config.yaml). To rebuild only the page: `python -m src.dashboard --open`.

| Tab | Shows |
|---|---|
| Performance | when the data was last updated (the dot turns amber if a daily run was missed), series and game accuracy on every match predicted without seeing the result, the full track record, and a calibration chart |
| Predictions | upcoming matches with the predicted winner, and a predictor for any two active teams (best-of, LAN, playoffs, international). Each upcoming match shows Pinnacle's series-winner odds (from OddsPapi, see below) and whether either side is worth a bet at them. **Enter bet.gg odds** (`dashboard.my_bookmaker`) to check your own bookmaker's odds instead: it shows the implied chance (with and without the margin), the model's chance, and the expected return `model % × odds − 1`; "Worth it" needs at least `dashboard.value_min_edge` (5%). Typed odds are saved in your browser only |
| Teams | a profile for any team (search, or click a team name anywhere): rating and rank, current roster with player ratings, rating chart, upcoming matches, results by season with the model's pick, head-to-head against every opponent |
| Match history | every finished series since 2021-22 with game scores; from the holdout season on, the model's pre-match pick |
| Player/Team trends | rating history for teams or players (switch with the slicer), with rankings |
| About | how the model was trained and how it predicts |

"Predicted without seeing the result" means the holdout season (the model was trained only on earlier seasons) plus
every prediction the daily run logged before a match. The any-matchup predictor works without Python: the daily run
precomputes every pair of active teams with the production model (`matchup_table` in `src/predict/predict.py`), and
the page adds the match settings. A test checks it gives the same numbers as `python -m src.predict --team-a ...`.
Settings are under `dashboard:` in config.yaml; the page layout is `src/dashboard_template.html`.

### Bookmaker odds (OddsPapi)
`python -m src.odds` (part of `run_all`) fetches series-winner odds for upcoming Rocket League matches from
[OddsPapi](https://oddspapi.io) into `data/odds.json`, and the dashboard matches them to Liquipedia's upcoming matches by
start time and team names. It needs a free OddsPapi key in `ODDSPAPI_API_KEY` (`.env`, or the repository secret on
GitHub Actions); without one it does nothing. The free plan allows 250 requests a month, so a refresh (about 2 requests)
runs at most every 4 hours and only while an RLCS match is within 48 hours, and stops for the month at 230 requests,
counted in `data/odds.json`. Settings are under `odds:` in config.yaml (`bookmakers` adds books, one request each).
`python -m src.odds --force` refreshes now.
### Team logos
`python -m src.ingest.logos` (part of `run_all`) puts each team's logo next to its name on the dashboard. It expands
Liquipedia's `{{TeamIcon}}` template for every active team (light-mode and dark-mode icons where Liquipedia has both),
downloads a small thumbnail once and stores it as a WebP icon in `data/raw/liquipedia/logos/` (kept in the Actions cache).
The first run fetches every active team's logo (a few minutes at Liquipedia's request pace); later runs only look up new
teams, and each team again after `logos.recheck_days`. Logos belong to the teams; Liquipedia hosts them as fair-use logos,
and the page footer says so. Settings are under `logos:` in config.yaml.

### Website (GitHub + Vercel)
The dashboard can also be a public website. The code lives on the repo's `main` branch; the page is pushed to
a separate `site` branch that holds only `index.html` and is replaced by one new commit each time (so a daily
2-3 MB page does not bloat the history). Vercel deploys the `site` branch.

- Publish by hand: `python -m src.publish` (needs a `git remote` named `origin` you can push to).
- Publish every daily run: set `publish.enabled: true` in config.yaml. A failed push is logged and does not fail the run.
- Vercel: Production Branch `site` (Settings → Environments → Production → Branch Tracking). The published `vercel.json` makes it a static page whatever the framework preset says.
- Only the page is published. The data (`data/`), models, logs and `.env` stay on your computer (see `.gitignore`).

### Daily run on GitHub Actions (no computer needed)
`.github/workflows/daily.yml` runs `python -m src.run_all` on GitHub's servers and publishes the website, so your
own computer can be off. It wakes every 30 minutes and does the full update (about 8 minutes) only while an RLCS event
is on, when a known match starts within a few hours, or once a day at 13:00 UTC; otherwise it stops after a few
seconds (`src/match_window.py`, settings under `server:` in config.yaml). The repo is public, so Actions minutes are free.
For a refresh right now, use the "Run workflow" button (it always does the full update).
- The ballchasing key is the repo secret `BALLCHASING_API_KEY` (Settings → Secrets and variables → Actions).
- The downloaded data (`data/raw`, about 1 GB) is kept in the GitHub Actions cache between runs. If the cache is
  ever gone (GitHub drops entries unused for 7 days), the next run downloads everything again, which takes hours.
- After each run the prediction log and `data/match_window.json` are committed to `main`: `git pull` to get them locally.
- Run it by hand: Actions tab → "Stats update" → "Run workflow". The run log is kept as an artifact for 14 days.
- **It keeps itself going.** GitHub's schedule only fires about once a day here, so each run starts the next one.
  Cancelling a run no longer stops that: the cancelled run (or `.github/workflows/restart.yml`) starts a fresh one,
  and an Odds refresh or Layout deploy also starts one if none is queued or running. To really stop the updates,
  disable the workflow (Actions tab → "Stats update" → "..." → Disable workflow).
- **Offseason pause.** Between RLCS events, disable the "Stats update" workflow (as above): no more pipeline
  runs, so no Liquipedia, ballchasing or OddsPapi calls. While it is disabled, `.github/workflows/event-watch.yml`
  ("New event watch") checks Liquipedia once a day (`src/event_watch.py`, about 5-10 requests). When a new S/A-Tier
  RLCS event is announced it opens a GitHub issue assigned to you, which GitHub emails you (as long as email is on
  under GitHub Settings → Notifications). Three days before the event starts (`server.resume_days_before_event`)
  it re-enables "Stats update" and starts a run, so the site is live again before the first match. To resume
  sooner, choose "Enable workflow" on the "Stats update" page. Each event is announced once
  (`data/event_watch.json`). GitHub turns off scheduled workflows in a repo with no commits for 60 days (it emails
  a warning first): if that happens, re-enable "New event watch" from the Actions tab.
- **Layout changes go live on their own.** Merging a change to the page (`src/dashboard_template.html`,
  `src/dashboard.py` or `assets/`) to `main` starts `.github/workflows/layout.yml` ("Layout deploy"), which rebuilds
  the page from the numbers the last stats update saved and publishes it in a couple of minutes, without
  re-running the pipeline. The stats update always publishes with the newest layout on `main`, so the two never
  undo each other. If the page needs a new table the last stats update didn't build, the layout deploy fails;
  the next stats update (or its "Run workflow" button) publishes it instead.
- Use either this or the Mac/Windows schedule, not both: two machines publishing would overwrite each other.
  (`python -m src.schedule_mac uninstall` removes the Mac job.)
- Uses `requirements-lock.txt` (exact versions) and Python 3.9, the same as the local environment.

### Power BI tables
| Table | One row per | Use for |
|---|---|---|
| `pbi_predictions_upcoming` | upcoming series | match cards: series and per-game odds, expected lineups |
| `pbi_prediction_log` | prediction made (every run) | track record: filter `is_final_pre_match = 1`, then `correct`, `series_log_loss` |
| `pbi_team_ratings_current` | active team | power rankings (overall and by region), current lineup, recent win rate |
| `pbi_player_ratings_history` | player per series | rating over time (`rating_after` by `date`), slicers on player, team, region |

Relationships (if you want them): `pbi_prediction_log[match_id]` and `pbi_predictions_upcoming[match_id]` ->
`matches[match_id]`; `pbi_player_ratings_history[team_id]` and `pbi_team_ratings_current[team_id]` -> `teams[team_id]`.
Credit Liquipedia (CC-BY-SA) on the report.

**Option A: CSV (simplest).** Every `pbi_` table is also written to `outputs\powerbi\*.csv` each run.
Power BI Desktop: Get Data -> Text/CSV (one file) or Folder (all of them). Set `region` columns to Text so
"NA" (North America) isn't read as blank. Refresh after each run.

**Option B: ODBC (straight from the database, all tables).**
1. Install the 64-bit SQLite ODBC driver (http://www.ch-werner.de/sqliteodbc/, `sqliteodbc_w64.exe`).
2. Windows "ODBC Data Sources (64-bit)" -> User DSN -> Add -> "SQLite3 ODBC Driver" -> Database Name:
   the full path to `data\rlcs.db`. Name it e.g. `rlcs`.
3. Power BI: Get Data -> ODBC -> DSN `rlcs` -> pick the `pbi_` tables (and `matches`, `teams`, `events` if useful).
Don't refresh Power BI while `run_all` is writing the database. Schedule them at different times.

### Daily run with Windows Task Scheduler
`run_all.bat` (in the project root) runs the pipeline with the project's virtual environment.
1. Task Scheduler -> Create Task. General: "Run whether user is logged on or not".
2. Triggers: New -> Daily, e.g. 06:00.
3. Actions: New -> Start a program -> Program/script: the full path to `run_all.bat`;
   Start in: the project folder (e.g. `C:\Users\you\rlcs-predictor`).
4. Settings: "Stop the task if it runs longer than" 3 hours. A run takes ~5-20 min (about an hour while the
   stats backfill is catching up: 900 replays per run, resuming where it left off).

Or from an admin PowerShell (edit the path):
```powershell
schtasks /Create /TN "RLCS predictor" /SC DAILY /ST 06:00 /TR "C:\Users\you\rlcs-predictor\run_all.bat"
```
"Last Run Result" 0x0 means success. Details are in `outputs\logs\pipeline.log`.
