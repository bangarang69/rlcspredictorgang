-- RLCS database schema. Rebuilt from the raw cache (data/raw/) by src/clean/build_db.py.
-- All dates are UTC, ISO 8601 text ('2024-02-09T16:00:00Z'), which Power BI reads as datetime.

DROP TABLE IF EXISTS game_players;
DROP TABLE IF EXISTS listed_lineups;
DROP TABLE IF EXISTS upcoming_matches;
DROP TABLE IF EXISTS rosters;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS matches;
DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS team_aliases;
DROP TABLE IF EXISTS teams;
DROP TABLE IF EXISTS player_aliases;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS data_issues;
DROP TABLE IF EXISTS meta;

CREATE TABLE events (
    event_id          TEXT PRIMARY KEY,      -- Liquipedia page title
    name              TEXT,
    season            TEXT,                  -- '2021-22', '2024', ...
    split             TEXT,                  -- 'Fall', 'Major 1', 'Boston Major', ...
    tier              INTEGER,               -- Liquipedia tier: 1 = S, 2 = A
    region            TEXT,                  -- EU, NA, OCE, SAM, MENA, APAC, APAC-N, APAC-S, SSA, INTL
    mode              TEXT,
    is_lan            INTEGER,
    is_international  INTEGER,               -- cross-region event (Majors, Worlds)
    start_date        TEXT,
    end_date          TEXT,
    prize_pool_usd    REAL,
    liquipedia_url    TEXT
);

CREATE TABLE teams (
    team_id     TEXT PRIMARY KEY,            -- Liquipedia team page (after following redirects)
    name        TEXT,
    region      TEXT,                        -- most frequent region of the regional events it played
    first_seen  TEXT,
    last_seen   TEXT
);

CREATE TABLE team_aliases (
    alias       TEXT,
    alias_type  TEXT,                        -- liquipedia_code | liquipedia_page | ballchasing_name
    team_id     TEXT REFERENCES teams(team_id),
    note        TEXT,
    PRIMARY KEY (alias, alias_type)
);

CREATE TABLE players (
    player_id        TEXT PRIMARY KEY,       -- platform account id, e.g. 'steam:76561198960239428'
    name             TEXT,                   -- most recent in-game name
    liquipedia_name  TEXT,                   -- matched from event rosters (NULL if not matched)
    region           TEXT,                   -- region of the player's most recent regional event
    country          TEXT,
    first_seen       TEXT,
    last_seen        TEXT
);

CREATE TABLE player_aliases (
    player_id   TEXT REFERENCES players(player_id),
    name        TEXT,
    first_seen  TEXT,
    last_seen   TEXT,
    PRIMARY KEY (player_id, name)
);

CREATE TABLE matches (                       -- one row per series
    match_id         TEXT PRIMARY KEY,
    event_id         TEXT REFERENCES events(event_id),
    stage            TEXT,                   -- Liquipedia heading path, e.g. 'Results > Swiss Stage > Round 1'
    round            TEXT,                   -- matchlist / bracket title
    date             TEXT,
    date_has_time    INTEGER,
    team_a_id        TEXT REFERENCES teams(team_id),
    team_b_id        TEXT REFERENCES teams(team_id),
    best_of          INTEGER,
    games_a          INTEGER,
    games_b          INTEGER,
    winner_id        TEXT,
    is_forfeit       INTEGER,
    set_number       INTEGER,                -- for 2021-22 multi-set grand finals, else NULL
    liquipedia_key   TEXT,
    bc_group_id      TEXT,
    has_replays      INTEGER,
    link_method      TEXT                    -- how replays were tied to this series: liquipedia_link | score_and_date | teams_and_date | none | ballchasing_only
);

CREATE TABLE games (
    game_id           TEXT PRIMARY KEY,      -- ballchasing replay id, or '<match_id>#g<n>' if no replay
    match_id          TEXT REFERENCES matches(match_id),
    game_number       INTEGER,
    date              TEXT,
    team_a_goals      INTEGER,
    team_b_goals      INTEGER,
    overtime          INTEGER,
    duration_seconds  INTEGER,
    map               TEXT,
    source            TEXT,                  -- ballchasing | liquipedia
    team_a_color      TEXT,                  -- blue | orange (NULL if no replay)
    has_player_stats  INTEGER                -- 1 if full per-player stats were pulled
);

CREATE TABLE rosters (                       -- who actually played for each team in each game
    game_id       TEXT REFERENCES games(game_id),
    team_id       TEXT,
    side          TEXT,                      -- 'a' or 'b'
    player1_id    TEXT,
    player2_id    TEXT,
    player3_id    TEXT,
    roster_key    TEXT,                      -- the 3 player ids sorted and joined with '|'
    n_players     INTEGER,                   -- 4+ means someone was swapped in mid-game
    has_sub       INTEGER,                   -- 1 if someone outside the team's core trio for that event played
    lineup_source TEXT,                      -- replay | liquipedia_roster (no replay: the team's listed starting 3 for that event)
    PRIMARY KEY (game_id, side)
);

CREATE TABLE game_players (
    game_id               TEXT REFERENCES games(game_id),
    player_id             TEXT REFERENCES players(player_id),
    team_id               TEXT,
    side                  TEXT,
    play_seconds          REAL,
    score                 INTEGER,
    mvp                   INTEGER,
    goals                 INTEGER,
    assists               INTEGER,
    saves                 INTEGER,
    shots                 INTEGER,
    demos_inflicted       INTEGER,
    demos_taken           INTEGER,
    boost_bpm             REAL,
    boost_avg_amount      REAL,
    boost_collected       REAL,
    boost_stolen          REAL,
    pct_zero_boost        REAL,
    pct_full_boost        REAL,
    avg_speed             REAL,
    pct_supersonic        REAL,
    avg_distance_to_ball  REAL,
    pct_defensive_third   REAL,
    pct_offensive_third   REAL,
    pct_behind_ball       REAL,
    PRIMARY KEY (game_id, player_id)
);

CREATE TABLE listed_lineups (                -- each team's listed starting 3 per event (Liquipedia)
    event_id    TEXT REFERENCES events(event_id),
    team_id     TEXT,
    player1_id  TEXT,
    player2_id  TEXT,
    player3_id  TEXT,
    PRIMARY KEY (event_id, team_id)
);

CREATE TABLE upcoming_matches (              -- scheduled series with both teams known and no result yet
    match_id       TEXT PRIMARY KEY,         -- same id the series gets in `matches` once played
    event_id       TEXT REFERENCES events(event_id),
    stage          TEXT,
    round          TEXT,
    date           TEXT,
    date_has_time  INTEGER,
    team_a_id      TEXT,
    team_b_id      TEXT,
    best_of        INTEGER
);

CREATE TABLE data_issues (                   -- cases flagged for review instead of guessed
    issue_type  TEXT,
    severity    TEXT,                        -- info | warning | error
    entity      TEXT,                        -- match | game | team | player | event
    entity_id   TEXT,
    detail      TEXT
);

CREATE TABLE IF NOT EXISTS ingest_log (      -- kept across rebuilds
    run_at   TEXT,
    source   TEXT,
    step     TEXT,
    fetched  INTEGER,
    cached   INTEGER,
    failed   INTEGER
);

CREATE INDEX idx_matches_event ON matches(event_id);
CREATE INDEX idx_games_match ON games(match_id);
CREATE INDEX idx_games_date ON games(date);
CREATE INDEX idx_gp_player ON game_players(player_id);

CREATE TABLE meta (                          -- facts about this build, e.g. when Liquipedia was last checked
    key   TEXT PRIMARY KEY,
    value TEXT
);
