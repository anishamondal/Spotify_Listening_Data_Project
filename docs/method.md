### Data

Spotify's **account data** export: one row per play with the end time (UTC),
artist, track and milliseconds played. Times are converted to local time
(`LOCAL_TZ`, default `America/Los_Angeles`). Podcasts and audiobooks are left
out. If the richer **extended streaming history** export is in `data/raw/`, the
pipeline uses it instead, together with Spotify's own `skipped` flag.

### Defining a skip

The account export does not record song lengths, so each song's length is
estimated from my own plays: the **most common play length, rounded to the
second**, among plays of at least 30 seconds. Full plays dominate, so this lands
on the true length. The longest play is not used, because glitches
occasionally log plays longer than the song. Songs whose most common length
appears only once are left out (about 1.5% of plays).

A play is a **skip if it stopped before 50% of the song**. Plays split sharply
into "finished" and "stopped almost at once", so the cutoff matters little: 25%
gives a 4.3% skip rate, 50% gives 5.3% and 80% gives 6.4%.

### Features (all known before the song starts)

| Feature | Meaning |
|---|---|
| Daypart | night 0–6, morning 6–12, afternoon 12–18, evening 18–24 |
| Weekend | Saturday or Sunday |
| On repeat | same song as the play before |
| First listen | never played this song before |
| Song / artist familiarity | log(1 + earlier plays of the song / the artist) |
| Previous song skipped | skip on the play right before |
| Recent skips | skips among the 10 plays before |
| Session position | log of the song's number in the session (a new session starts after 30+ min of silence) |

All features are built in SQL with window functions (`sql/features.sql`).

### Model

A logistic regression (`statsmodels`) with standard errors **clustered by
song**, because plays of the same song are not independent. Coefficients are
reported as odds ratios with 95% confidence intervals.

### Validation

The model is fit on the first 80% of plays in time order and scored on the last
20%, so it is always predicting the future. It is compared with a baseline that
always predicts the average skip rate and with a gradient-boosted tree model
(`scikit-learn`) as a flexible benchmark.

### Limitations

- The skip label is estimated, not reported by Spotify.
- This is observational: the effects are associations, not causes. For
  example, skipping more in the morning may be about *what* I play in the
  morning.
- No song attributes (tempo, genre): Spotify's audio-features API is closed to
  new apps.
