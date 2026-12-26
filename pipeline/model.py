"""Fit the skip model and save its results to artifacts/.

The main model is a logistic regression (statsmodels), so every effect comes
with an odds ratio and a confidence interval. Standard errors are clustered by
track, because plays of the same song are not independent.

To check that the model predicts and doesn't just describe, it is also fit on
the first 80% of plays (in time order) and scored on the last 20%, next to a
gradient-boosted tree model as a flexible benchmark.

Usage:
    python -m pipeline.model
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "spotify.db"
ARTIFACTS = ROOT / "artifacts"

DAYPARTS = ["night", "morning", "afternoon", "evening"]  # 0-5, 6-11, 12-17, 18-23

FORMULA = (
    "skipped ~ C(daypart, Treatment('evening')) + is_weekend"
    " + is_repeat + is_first_listen"
    " + np.log1p(prior_track_plays) + np.log1p(prior_artist_plays)"
    " + prev_skipped + I(recent_skip_rate * 10) + np.log(session_position)"
)

# Plain-English names for the coefficient table and the app.
LABELS = {
    "C(daypart, Treatment('evening'))[T.night]": "Night (12–6 am) vs evening",
    "C(daypart, Treatment('evening'))[T.morning]": "Morning (6 am–12) vs evening",
    "C(daypart, Treatment('evening'))[T.afternoon]": "Afternoon (12–6 pm) vs evening",
    "is_weekend": "Weekend",
    "is_repeat": "Same song as the one before (on repeat)",
    "is_first_listen": "First time hearing the song",
    "np.log1p(prior_track_plays)": "Plays of this song so far (×2.7)",
    "np.log1p(prior_artist_plays)": "Plays of this artist so far (×2.7)",
    "prev_skipped": "Skipped the previous song",
    "I(recent_skip_rate * 10)": "Each skip among the 10 songs before",
    "np.log(session_position)": "Further into the session (×2.7 songs)",
}

FEATURES = [
    "hour", "is_weekend", "is_repeat", "is_first_listen", "prior_track_plays",
    "prior_artist_plays", "prev_skipped", "recent_skip_rate", "session_position",
]


def load_features(db_path: Path = DEFAULT_DB) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM play_features WHERE has_duration ORDER BY play_id", con)
    con.close()
    df["daypart"] = pd.Categorical(
        np.array(DAYPARTS)[df["hour"] // 6], categories=DAYPARTS
    )
    return df


def fit_logit(df: pd.DataFrame):
    return smf.logit(FORMULA, data=df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["track_id"]}
    )


def _scores(y, p) -> dict:
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def main(db_path: Path = DEFAULT_DB) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    df = load_features(db_path)
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]

    # --- Out-of-time evaluation -------------------------------------------
    holdout_logit = fit_logit(train)
    p_logit = holdout_logit.predict(test)

    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    gbm.fit(train[FEATURES], train["skipped"])
    p_gbm = gbm.predict_proba(test[FEATURES])[:, 1]

    p_base = np.full(len(test), train["skipped"].mean())

    metrics = {
        "n_plays": int(len(df)),
        "n_tracks": int(df["track_id"].nunique()),
        "skip_rate": round(float(df["skipped"].mean()), 4),
        "train_period": [train["started_at_local"].iloc[0], train["started_at_local"].iloc[-1]],
        "test_period": [test["started_at_local"].iloc[0], test["started_at_local"].iloc[-1]],
        "test_skip_rate": round(float(test["skipped"].mean()), 4),
        "holdout": {
            "baseline (average skip rate)": _scores(test["skipped"], p_base),
            "logistic regression": _scores(test["skipped"], p_logit),
            "gradient boosting": _scores(test["skipped"], p_gbm),
        },
    }

    calib = (
        pd.DataFrame({"predicted": p_logit, "actual": test["skipped"].values})
        .assign(bin=lambda d: pd.qcut(d["predicted"], 10, labels=False, duplicates="drop"))
        .groupby("bin")
        .agg(predicted=("predicted", "mean"), actual=("actual", "mean"), n=("actual", "size"))
    )
    calib.to_csv(ARTIFACTS / "calibration.csv")

    # --- Final model on all plays, for interpretation ---------------------
    model = fit_logit(df)
    ci = model.conf_int()
    coefs = pd.DataFrame(
        {
            "term": model.params.index,
            "label": [LABELS.get(t, t) for t in model.params.index],
            "coef": model.params.values,
            "odds_ratio": np.exp(model.params.values),
            "or_low": np.exp(ci[0].values),
            "or_high": np.exp(ci[1].values),
            "p_value": model.pvalues.values,
        }
    )
    coefs.to_csv(ARTIFACTS / "coefficients.csv", index=False)
    metrics["pseudo_r2"] = round(float(model.prsquared), 4)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    model.remove_data()
    model.save(ARTIFACTS / "skip_model.pickle")

    print(json.dumps(metrics, indent=2))
    print(coefs[coefs.term != "Intercept"][["label", "odds_ratio", "or_low", "or_high", "p_value"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
