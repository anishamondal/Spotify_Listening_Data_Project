-- One row per play with the skip label and every model feature.
-- Every feature uses only information available *before* the play started,
-- so the model never peeks at the future.

DROP VIEW IF EXISTS play_features;

CREATE VIEW play_features AS
WITH base AS (
    SELECT
        p.play_id,
        p.track_id,
        t.artist_id,
        p.ended_at_local,
        datetime(p.ended_at_local, printf('-%d seconds', p.ms_played / 1000)) AS started_at_local,
        p.ms_played,
        d.duration_ms,
        MIN(1.0, p.ms_played * 1.0 / d.duration_ms) AS frac_played,
        p.reported_skipped,
        p.shuffle
    FROM plays p
    JOIN tracks t USING (track_id)
    LEFT JOIN track_durations d USING (track_id)
),
labeled AS (
    SELECT *,
        -- Skip = stopped before half the song. Spotify's own flag wins when the
        -- extended export provides it. Tracks with no length estimate fall back
        -- to the common "under 30 seconds" rule.
        COALESCE(
            reported_skipped,
            CASE WHEN duration_ms IS NOT NULL THEN frac_played < 0.5
                 ELSE ms_played < 30000 END
        ) AS skipped
    FROM base
),
seq AS (
    SELECT *,
        LAG(ended_at_local) OVER w AS prev_ended_at,
        LAG(track_id)       OVER w AS prev_track_id,
        LAG(skipped)        OVER w AS prev_skipped,
        AVG(skipped) OVER (ORDER BY play_id ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING)
                                   AS recent_skip_rate,
        ROW_NUMBER() OVER (PARTITION BY track_id  ORDER BY play_id) - 1 AS prior_track_plays,
        ROW_NUMBER() OVER (PARTITION BY artist_id ORDER BY play_id) - 1 AS prior_artist_plays,
        FIRST_VALUE(started_at_local) OVER (PARTITION BY track_id ORDER BY play_id)
                                   AS track_first_played_at
    FROM labeled
    WINDOW w AS (ORDER BY play_id)
),
sessions AS (
    SELECT *,
        -- A new listening session starts after a gap of more than 30 minutes.
        CASE WHEN prev_ended_at IS NULL
               OR (julianday(started_at_local) - julianday(prev_ended_at)) * 1440 > 30
             THEN 1 ELSE 0 END AS new_session
    FROM seq
),
numbered AS (
    SELECT *,
        SUM(new_session) OVER (ORDER BY play_id) AS session_id
    FROM sessions
)
SELECT
    play_id,
    track_id,
    artist_id,
    started_at_local,
    ms_played,
    duration_ms,
    frac_played,
    CAST(skipped AS INTEGER)                               AS skipped,
    duration_ms IS NOT NULL                                AS has_duration,
    -- time
    CAST(strftime('%H', started_at_local) AS INTEGER)      AS hour,
    CAST(strftime('%w', started_at_local) AS INTEGER)      AS weekday,   -- 0 = Sunday
    CASE WHEN strftime('%w', started_at_local) IN ('0', '6') THEN 1 ELSE 0 END AS is_weekend,
    -- familiarity
    prior_track_plays,
    prior_artist_plays,
    CASE WHEN prior_track_plays = 0 THEN 1 ELSE 0 END      AS is_first_listen,
    julianday(started_at_local) - julianday(track_first_played_at) AS days_since_first_play,
    -- context
    session_id,
    ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY play_id) AS session_position,
    CASE WHEN prev_track_id = track_id THEN 1 ELSE 0 END   AS is_repeat,
    CAST(COALESCE(prev_skipped, 0) AS INTEGER)             AS prev_skipped,
    COALESCE(recent_skip_rate, 0)                          AS recent_skip_rate,
    shuffle
FROM numbered;
