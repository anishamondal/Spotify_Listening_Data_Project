-- Estimate each song's length from your own plays.
--
-- The account-data export has no song length, and the single longest play is
-- unreliable (glitches occasionally log a play longer than the song). Full
-- plays dominate, so the most common play length, rounded to the second, is
-- the song length. Plays under 30 s are ignored so instant skips can't win.
-- A length seen only once is too weak to trust, so those tracks are left out.

DROP TABLE IF EXISTS track_durations;

CREATE TABLE track_durations AS
WITH secs AS (
    SELECT track_id, CAST(ROUND(ms_played / 1000.0) AS INTEGER) AS sec
    FROM plays
    WHERE ms_played >= 30000
),
counts AS (
    SELECT track_id, sec, COUNT(*) AS n
    FROM secs
    GROUP BY track_id, sec
),
ranked AS (
    SELECT track_id, sec, n,
           ROW_NUMBER() OVER (PARTITION BY track_id ORDER BY n DESC, sec DESC) AS rn
    FROM counts
)
SELECT track_id,
       sec * 1000 AS duration_ms,
       n          AS plays_at_duration
FROM ranked
WHERE rn = 1 AND n >= 2;
