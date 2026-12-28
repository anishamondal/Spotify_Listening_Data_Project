# What makes me skip a song?

**[▶ Open the live app](https://spotifylisteningdataproject-f4wjguusbu8bpcbfpwtte7.streamlit.app/)**

![Skip rate by hour of day and by weekday](docs/images/when-i-skip.jpg)

An analysis of my own Spotify listening history: about **49,000 plays** over a
year, loaded into a **SQLite** database, with features built in **SQL**, explained
with a **logistic regression** and explored in an interactive **Streamlit** app.

## Findings

Holding everything else fixed (odds ratios, 95% CIs clustered by song):

| | Effect on the odds of skipping |
|---|---|
| Skipped the previous song | **2.7×** (2.4–3.2) |
| Each skip among the 10 songs before | **1.4×** each (1.33–1.41) |
| Morning, vs evening | **1.8×** (1.6–2.1) |
| Afternoon, vs evening | **1.6×** (1.4–1.8) |
| Same song as the one before (on repeat) | **61% lower** (53–67%) |
| Further into a listening session | **26% lower** per ×2.7 songs |
| More plays of the song so far | **18% lower** per ×2.7 plays |
| Weekend | **19% lower** (9–28%) |

- **Skipping comes in streaks.** One skip is the strongest predictor of the next.
  Once I'm hunting for a song, I keep hunting.
- **I skip in the daytime and settle in at night.** Morning and afternoon plays
  are skipped far more than evening ones.
- **Replays are almost never skipped**, and familiar songs less than new ones.
- **First listens look risky, but that's context.** New songs are skipped 31% of
  the time against 5% overall. With streaks and time of day accounted for, the
  effect of a first listen alone isn't significant.
- **My skip rate roughly doubled in the last two months** (10% vs 5%).

![Odds ratios from the logistic regression](docs/images/what-drives-skips.jpg)

Tested on the newest 20% of plays, which the model never saw, it ranks skips
with **AUC 0.86**, against 0.87 for a gradient-boosted tree. The simple,
interpretable model gives up almost nothing.

Full details: [docs/method.md](docs/method.md).

## How it works

```
data/raw/*.json ─► pipeline/ingest.py ─► data/spotify.db ─► pipeline/model.py ─► artifacts/ ─► app/
                    (pandas → SQLite)     sql/*.sql views     (statsmodels)                    (Streamlit)
```

| Path | What it does |
|---|---|
| `sql/schema.sql` | `artists`, `tracks`, `plays` tables |
| `sql/track_durations.sql` | estimates each song's length from my plays |
| `sql/features.sql` | `play_features` view: the skip label and model features, built with window functions |
| `pipeline/ingest.py` | reads either Spotify export format into SQLite |
| `pipeline/model.py` | logistic regression, out-of-time validation, calibration |
| `app/streamlit_app.py` | the interactive app |
| `scripts/make_sample_data.py` | synthetic data so anyone can run it |

**Defining a skip.** The basic export has no song lengths, so each song's length
is the most common play length in my history. A play counts as a skip if it
stopped before half the song. The result barely moves at other cutoffs.

## Run it

```bash
make setup          # virtual environment + dependencies
make all            # build the database and fit the model
make app            # open the app
```

My own listening history is published in `data/published/`, so the app shows
my real results out of the box. Synthetic data in `data/sample/` is also
included (`make sample` regenerates it). To analyse your own history instead, request your data from Spotify (Account → Privacy settings),
unzip the `StreamingHistory_music_*.json` or `Streaming_History_Audio_*.json`
files into `data/raw/`, and run `make all`. Set `LOCAL_TZ` (for example
`LOCAL_TZ=America/New_York make all`) if you're not on Pacific time.

Files in `data/raw/` and the built database are git-ignored.

## Tech

Python · SQLite · SQL window functions · pandas · statsmodels · scikit-learn · Streamlit · Plotly
