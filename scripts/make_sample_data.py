"""Generate synthetic listening history in Spotify's account-data format.

The repo ships this instead of real listening data, so anyone can run the
pipeline and the app. Artists and songs are invented. Skips follow a simple
built-in rule (more in the morning, on new songs and in streaks; less on
replays), so the model has something real to find.

Usage:
    python scripts/make_sample_data.py
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
rng = np.random.default_rng(42)

ADJ = ["Velvet", "Paper", "Neon", "Quiet", "Golden", "Hollow", "Silver", "Wild", "Lunar", "Static"]
NOUN = ["Pines", "Harbor", "Echoes", "Satellites", "Foxes", "Rivers", "Signals", "Lanterns"]
WORDS = ["Midnight", "Glass", "Summer", "Drive", "Static", "Bloom", "Orbit", "Tide", "Ember",
         "Hallway", "Polaroid", "Gravity", "Undertow", "Daylight", "Fever", "Window"]

artists = [f"{a} {n}" for a in ADJ for n in NOUN]
rng.shuffle(artists)
artists = artists[:60]
artist_pull = rng.dirichlet(np.full(len(artists), 0.4))  # a few favourite artists

tracks = []
for i, artist in enumerate(artists):
    for _ in range(rng.integers(3, 12)):
        name = " ".join(rng.choice(WORDS, size=rng.integers(1, 3), replace=False))
        tracks.append(
            {"artist": artist, "name": name, "ms": int(rng.normal(205, 40) * 1000),
             "appeal": rng.normal(0, 1), "w": artist_pull[i]}
        )
weights = np.array([t["w"] for t in tracks])
weights /= weights.sum()

plays, play_counts = [], np.zeros(len(tracks), int)
start = datetime(2026, 1, 1)
recent = []

for day in range(180):
    date = start + timedelta(days=day)
    for _ in range(rng.integers(1, 4)):  # 1–3 listening sessions a day
        t = date + timedelta(hours=float(rng.choice([1, 8, 13, 17, 20, 22])),
                             minutes=int(rng.integers(0, 60)))
        prev, prev_skip = None, 0
        for pos in range(1, int(rng.integers(5, 40))):
            repeat = prev is not None and rng.random() < 0.5
            k = prev if repeat else int(rng.choice(len(tracks), p=weights))
            tr = tracks[k]
            logit = (-3.2 + 1.0 * (8 <= t.hour < 12) + 0.6 * (12 <= t.hour < 18)
                     - 0.3 * (date.weekday() >= 5) - 1.0 * repeat
                     + 1.2 * (play_counts[k] == 0) - 0.15 * np.log1p(play_counts[k])
                     + 1.0 * prev_skip + 2.0 * np.mean(recent[-10:] or [0])
                     - 0.6 * tr["appeal"])
            skip = rng.random() < 1 / (1 + np.exp(-logit))
            ms = int(tr["ms"] * rng.uniform(0, 0.45)) if skip else tr["ms"]
            if rng.random() < 0.002:  # the occasional glitchy, too-long play
                ms = int(tr["ms"] * 1.6)
            t += timedelta(milliseconds=ms)
            plays.append({"endTime": t.strftime("%Y-%m-%d %H:%M"), "artistName": tr["artist"],
                          "trackName": tr["name"], "msPlayed": ms})
            play_counts[k] += 1
            prev, prev_skip = k, int(skip)
            recent.append(int(skip))

OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("StreamingHistory_music_*.json"):
    old.unlink()
for i in range(0, len(plays), 10_000):
    (OUT / f"StreamingHistory_music_{i // 10_000}.json").write_text(
        json.dumps(plays[i:i + 10_000], indent=1)
    )
print(f"Wrote {len(plays):,} synthetic plays to {OUT}")
