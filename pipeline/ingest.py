"""Load Spotify streaming-history JSON files into a SQLite database.

Handles both export types:
  * Account data:              StreamingHistory_music_*.json
  * Extended streaming history: Streaming_History_Audio_*.json

Usage:
    python -m pipeline.ingest                 # data/raw, else data/published, else data/sample
    python -m pipeline.ingest --raw some/dir --db data/spotify.db
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
DEFAULT_DB = ROOT / "data" / "spotify.db"
LOCAL_TZ = os.environ.get("LOCAL_TZ", "America/Los_Angeles")


def _read_account(files: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(json.load(open(f, encoding="utf-8"))) for f in files])
    return pd.DataFrame(
        {
            "ended_at": pd.to_datetime(df["endTime"], utc=True),
            "artist_name": df["artistName"],
            "track_name": df["trackName"],
            "ms_played": df["msPlayed"].astype(int),
            "source_format": "account",
        }
    )


def _read_extended(files: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(json.load(open(f, encoding="utf-8"))) for f in files])
    df = df[df["master_metadata_track_name"].notna()]  # drop podcasts / audiobooks
    return pd.DataFrame(
        {
            "ended_at": pd.to_datetime(df["ts"], utc=True),
            "artist_name": df["master_metadata_album_artist_name"],
            "track_name": df["master_metadata_track_name"],
            "ms_played": df["ms_played"].astype(int),
            "source_format": "extended",
            "reported_skipped": _bool_col(df, "skipped"),
            "reason_end": df["reason_end"] if "reason_end" in df else None,
            "shuffle": _bool_col(df, "shuffle"),
            "platform": df["platform"] if "platform" in df else None,
        }
    )


def _bool_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df[name].map(lambda v: None if v is None or pd.isna(v) else int(bool(v)))


def read_raw(raw_dir: Path) -> pd.DataFrame:
    extended = sorted(glob.glob(str(raw_dir / "Streaming_History_Audio_*.json")))
    account = sorted(glob.glob(str(raw_dir / "StreamingHistory_music_*.json")))
    if extended:  # richer data wins when both are present
        df = _read_extended(extended)
    elif account:
        df = _read_account(account)
    else:
        raise FileNotFoundError(f"No Spotify streaming history JSON found in {raw_dir}")

    # Stable sort keeps the file order for plays that end in the same minute.
    df = df.sort_values("ended_at", kind="stable").reset_index(drop=True)
    df["ended_at_local"] = df["ended_at"].dt.tz_convert(LOCAL_TZ)
    return df


def build_db(df: pd.DataFrame, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript((SQL_DIR / "schema.sql").read_text())

    artists = pd.DataFrame({"artist_name": sorted(df["artist_name"].unique())})
    artists["artist_id"] = range(1, len(artists) + 1)
    df = df.merge(artists, on="artist_name")

    tracks = (
        df[["artist_id", "track_name"]].drop_duplicates().sort_values(["artist_id", "track_name"])
    )
    tracks["track_id"] = range(1, len(tracks) + 1)
    df = df.merge(tracks, on=["artist_id", "track_name"]).sort_values(
        ["ended_at"], kind="stable"
    )

    fmt = "%Y-%m-%d %H:%M:%S"
    plays = pd.DataFrame(
        {
            "play_id": range(1, len(df) + 1),
            "track_id": df["track_id"].values,
            "ended_at_utc": df["ended_at"].dt.strftime(fmt).values,
            "ended_at_local": df["ended_at_local"].dt.strftime(fmt).values,
            "ms_played": df["ms_played"].values,
            "source_format": df["source_format"].values,
        }
    )
    for col in ["reported_skipped", "reason_end", "shuffle", "platform"]:
        plays[col] = df[col].values if col in df else None

    artists[["artist_id", "artist_name"]].to_sql("artists", con, if_exists="append", index=False)
    tracks[["track_id", "artist_id", "track_name"]].to_sql(
        "tracks", con, if_exists="append", index=False
    )
    plays.to_sql("plays", con, if_exists="append", index=False)

    # Derived tables and views: estimated song lengths, then model features.
    con.executescript((SQL_DIR / "track_durations.sql").read_text())
    con.executescript((SQL_DIR / "features.sql").read_text())
    con.commit()

    n_plays, n_tracks, n_artists = con.execute(
        "SELECT (SELECT COUNT(*) FROM plays), (SELECT COUNT(*) FROM tracks),"
        " (SELECT COUNT(*) FROM artists)"
    ).fetchone()
    con.close()
    print(f"Wrote {db_path}: {n_plays:,} plays, {n_tracks:,} tracks, {n_artists:,} artists")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    raw = args.raw or find_source()
    print(f"Reading {raw.relative_to(ROOT) if raw.is_relative_to(ROOT) else raw}")
    build_db(read_raw(raw), args.db)


def find_source() -> Path:
    """Pick the input folder: your own export, then the published copy, then the sample."""
    for name in ["raw", "published", "sample"]:
        folder = ROOT / "data" / name
        if glob.glob(str(folder / "*.json")):
            return folder
    raise FileNotFoundError("No streaming history JSON in data/raw, data/published or data/sample")


if __name__ == "__main__":
    main()
