"""What makes me skip a song? An interactive look at my Spotify history.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import ingest, model as skip_model  # noqa: E402

DB = Path(os.environ.get("SPOTIFY_DB", ROOT / "data" / "spotify.db"))
ART = skip_model.ARTIFACTS
ACCENT = "#1DB954"
MUTED = "#9AA0A6"
WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

st.set_page_config(page_title="What makes me skip a song?", page_icon="⏭️", layout="wide")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def ensure_built() -> bool:
    """Build the database and model on first run (e.g. on Streamlit Cloud).

    Returns True if the app is showing the synthetic sample data.
    """
    source = ingest.find_source()
    if not DB.exists():
        ingest.build_db(ingest.read_raw(source), DB)
        skip_model.main(DB)
    elif not (ART / "skip_model.pickle").exists():
        skip_model.main(DB)
    return source.name == "sample"


@st.cache_data
def load():
    con = sqlite3.connect(DB)
    plays = pd.read_sql(
        """SELECT f.*, t.track_name, a.artist_name
           FROM play_features f
           JOIN tracks t USING (track_id)
           JOIN artists a ON a.artist_id = f.artist_id
           WHERE f.has_duration""",
        con,
        parse_dates=["started_at_local"],
    )
    con.close()
    coefs = pd.read_csv(ART / "coefficients.csv")
    calib = pd.read_csv(ART / "calibration.csv")
    metrics = json.loads((ART / "metrics.json").read_text())
    return plays, coefs, calib, metrics


@st.cache_resource
def load_model():
    from statsmodels.iolib.smpickle import load_pickle

    return load_pickle(ART / "skip_model.pickle")


using_sample = ensure_built()
plays, coefs, calib, metrics = load()
model = load_model()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("What makes me skip a song?")
st.caption(
    "An analysis of my own Spotify listening history, stored in SQLite and explained "
    "with a logistic regression. A play counts as a **skip** if it stopped before half "
    "the song."
)
if using_sample:
    st.info("Showing synthetic sample data. Put your Spotify export in `data/raw/` to see your own.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Plays analysed", f"{len(plays):,}")
c2.metric("Skip rate", f"{plays['skipped'].mean():.1%}")
c3.metric("Songs", f"{plays['track_id'].nunique():,}")
c4.metric("Model AUC on newest plays", f"{metrics['holdout']['logistic regression']['auc']:.2f}")

tab_overview, tab_drivers, tab_music, tab_predict, tab_method = st.tabs(
    ["When I skip", "What drives skips", "Artists & songs", "Will I skip it?", "Method"]
)

# --------------------------------------------------------------------------
# When I skip
# --------------------------------------------------------------------------
with tab_overview:
    left, right = st.columns(2)

    by_hour = plays.groupby("hour").agg(skip_rate=("skipped", "mean"), plays=("skipped", "size"))
    fig = px.bar(by_hour.reset_index(), x="hour", y="skip_rate", hover_data=["plays"],
                 color_discrete_sequence=[ACCENT])
    fig.update_layout(title="Skip rate by hour of day", yaxis_tickformat=".0%",
                      xaxis_title="Hour", yaxis_title=None, xaxis_dtick=3)
    left.plotly_chart(fig, use_container_width=True)

    heat = plays.pivot_table(index="weekday", columns="hour", values="skipped", aggfunc="mean")
    heat.index = [WEEKDAYS[i] for i in heat.index]
    fig = px.imshow(heat, color_continuous_scale="Greens", aspect="auto",
                    labels=dict(color="Skip rate", x="Hour", y=""))
    fig.update_layout(title="Skip rate by weekday and hour", coloraxis_colorbar_tickformat=".0%")
    right.plotly_chart(fig, use_container_width=True)

    weekly = (plays.set_index("started_at_local").resample("W")["skipped"]
              .agg(["mean", "size"]).query("size >= 50").reset_index())
    fig = px.line(weekly, x="started_at_local", y="mean", color_discrete_sequence=[ACCENT],
                  hover_data={"size": True})
    fig.update_layout(title="Weekly skip rate over time", yaxis_tickformat=".0%",
                      xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    rep = plays.groupby("is_repeat")["skipped"].mean().rename({0: "New song", 1: "Same song again"})
    fig = px.bar(rep.reset_index(), x="is_repeat", y="skipped", color_discrete_sequence=[ACCENT])
    fig.update_layout(title="Replays vs new songs", yaxis_tickformat=".0%",
                      xaxis_title=None, yaxis_title="Skip rate")
    left.plotly_chart(fig, use_container_width=True)

    streak = (plays.assign(prev=lambda d: d["prev_skipped"].map({0: "Previous song finished",
                                                                  1: "Previous song skipped"}))
              .groupby("prev")["skipped"].mean())
    fig = px.bar(streak.reset_index(), x="prev", y="skipped", color_discrete_sequence=[ACCENT])
    fig.update_layout(title="Skips come in streaks", yaxis_tickformat=".0%",
                      xaxis_title=None, yaxis_title="Skip rate")
    right.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# What drives skips
# --------------------------------------------------------------------------
with tab_drivers:
    st.subheader("Each effect, holding the others fixed")
    st.write(
        "Odds ratios from the logistic regression. Above 1 means *more* likely to skip, "
        "below 1 *less* likely. Bars are 95% confidence intervals, clustered by song."
    )
    c = coefs[coefs["term"] != "Intercept"].sort_values("odds_ratio")
    sig = c["p_value"] < 0.05
    fig = go.Figure(go.Scatter(
        x=c["odds_ratio"], y=c["label"], mode="markers",
        marker=dict(size=11, color=np.where(sig, ACCENT, MUTED)),
        error_x=dict(type="data", symmetric=False, array=c["or_high"] - c["odds_ratio"],
                     arrayminus=c["odds_ratio"] - c["or_low"], color="#777"),
        hovertemplate="%{y}<br>odds ratio %{x:.2f}<extra></extra>",
    ))
    fig.add_vline(x=1, line_dash="dash", line_color="#999")
    ticks = [0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4]
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks])
    fig.update_layout(xaxis_type="log", xaxis_title="Odds ratio (log scale)", height=480,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Grey points are not statistically significant (p ≥ 0.05).")

    st.subheader("In plain English")
    for _, r in c.sort_values("odds_ratio", ascending=False).iterrows():
        if r["p_value"] >= 0.05:
            continue
        if r["odds_ratio"] >= 1:
            st.markdown(f"- **{r['label']}**: {r['odds_ratio']:.1f}× the odds of skipping")
        else:
            st.markdown(f"- **{r['label']}**: {1 - r['odds_ratio']:.0%} lower odds of skipping")

    st.subheader("Does it predict, or just describe?")
    st.write(
        f"Trained on plays up to {metrics['train_period'][1][:10]} and tested on the "
        f"{metrics['n_plays'] - int(metrics['n_plays'] * 0.8):,} plays after it, "
        "which it never saw."
    )
    st.dataframe(pd.DataFrame(metrics["holdout"]).T.rename(
        columns={"auc": "AUC (higher better)", "log_loss": "Log loss (lower better)",
                 "brier": "Brier (lower better)"}), use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, calib["predicted"].max()], y=[0, calib["predicted"].max()],
                             mode="lines", line=dict(dash="dash", color="#999"), name="Perfect"))
    fig.add_trace(go.Scatter(x=calib["predicted"], y=calib["actual"], mode="markers+lines",
                             marker=dict(color=ACCENT, size=9), name="Model"))
    fig.update_layout(title="Calibration on held-out plays (deciles)", xaxis_title="Predicted",
                      yaxis_title="Actual skip rate", xaxis_tickformat=".0%",
                      yaxis_tickformat=".0%", height=380)
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# Artists & songs
# --------------------------------------------------------------------------
with tab_music:
    min_plays = st.slider("Minimum plays", 10, 300, 50, step=10)
    left, right = st.columns(2)

    art = (plays.groupby("artist_name").agg(plays=("skipped", "size"),
                                            skip_rate=("skipped", "mean"))
           .query("plays >= @min_plays"))
    for col, asc, title in [(left, False, "Most-skipped artists"),
                            (right, True, "Artists I never skip")]:
        top = art.sort_values(["skip_rate", "plays"], ascending=[asc, False]).head(15)
        fig = px.bar(top.reset_index(), x="skip_rate", y="artist_name", orientation="h",
                     hover_data=["plays"], color_discrete_sequence=[ACCENT if asc else "#E8603C"])
        fig.update_layout(title=title, xaxis_tickformat=".0%", yaxis_title=None,
                          xaxis_title="Skip rate", height=480,
                          yaxis=dict(autorange="reversed"))
        col.plotly_chart(fig, use_container_width=True)

    songs = (plays.groupby(["artist_name", "track_name"])
             .agg(plays=("skipped", "size"), skip_rate=("skipped", "mean"),
                  avg_share_played=("frac_played", "mean"))
             .query("plays >= @min_plays / 5").sort_values("skip_rate", ascending=False)
             .reset_index())
    st.subheader("Songs I skip most")
    st.dataframe(songs.head(25).style.format({"skip_rate": "{:.0%}", "avg_share_played": "{:.0%}"}),
                 use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------
with tab_predict:
    st.subheader("Will I skip the next song?")
    st.write("Describe the moment and the model estimates the chance you skip.")
    a, b = st.columns(2)
    hour = a.slider("Hour of day", 0, 23, 9)
    weekend = a.toggle("Weekend")
    repeat = a.toggle("Same song as the one before")
    track_plays = a.number_input("Times you've played this song before", 0, 5000, 10)
    first = track_plays == 0
    artist_plays = b.number_input("Times you've played this artist before", 0, 20000, 50)
    prev = b.toggle("Skipped the previous song")
    recent = b.slider("Skips among the last 10 songs", 0, 10, 1)
    pos = b.slider("Song number in this listening session", 1, 100, 5)

    x = pd.DataFrame(dict(
        daypart=pd.Categorical([skip_model.DAYPARTS[hour // 6]], categories=skip_model.DAYPARTS),
        is_weekend=[int(weekend)], is_repeat=[int(repeat)], is_first_listen=[int(first)],
        prior_track_plays=[track_plays], prior_artist_plays=[artist_plays],
        prev_skipped=[int(prev)], recent_skip_rate=[recent / 10], session_position=[pos],
    ))
    p = float(model.predict(x).iloc[0])
    base = plays["skipped"].mean()
    st.metric("Chance of skipping", f"{p:.0%}", f"{(p - base) * 100:+.0f} points vs average",
              delta_color="inverse")
    st.progress(min(p, 1.0))

# --------------------------------------------------------------------------
# Method
# --------------------------------------------------------------------------
with tab_method:
    st.markdown((ROOT / "docs" / "method.md").read_text())
