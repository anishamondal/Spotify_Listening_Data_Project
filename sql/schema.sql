-- Core tables for the Spotify listening history.
-- One row per artist, per track, and per play.

DROP TABLE IF EXISTS plays;
DROP TABLE IF EXISTS tracks;
DROP TABLE IF EXISTS artists;

CREATE TABLE artists (
    artist_id   INTEGER PRIMARY KEY,
    artist_name TEXT NOT NULL UNIQUE
);

CREATE TABLE tracks (
    track_id    INTEGER PRIMARY KEY,
    artist_id   INTEGER NOT NULL REFERENCES artists(artist_id),
    track_name  TEXT NOT NULL,
    UNIQUE (artist_id, track_name)
);

CREATE TABLE plays (
    play_id          INTEGER PRIMARY KEY,        -- chronological order
    track_id         INTEGER NOT NULL REFERENCES tracks(track_id),
    ended_at_utc     TEXT NOT NULL,              -- 'YYYY-MM-DD HH:MM:SS'
    ended_at_local   TEXT NOT NULL,              -- same, in LOCAL_TZ
    ms_played        INTEGER NOT NULL,
    source_format    TEXT NOT NULL,              -- 'account' or 'extended'
    -- Only present in the extended streaming history export:
    reported_skipped INTEGER,                    -- Spotify's own skip flag (0/1)
    reason_end       TEXT,
    shuffle          INTEGER,
    platform         TEXT
);

CREATE INDEX idx_plays_track ON plays(track_id);
CREATE INDEX idx_tracks_artist ON tracks(artist_id);
