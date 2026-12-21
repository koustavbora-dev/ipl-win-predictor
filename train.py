"""
Train the IPL win-probability model used by app.py.

Usage:
    pip install -r requirements.txt
    python train.py

Steps:
    1. Downloads IPL ball-by-ball data from Cricsheet (https://cricsheet.org)
    2. Rebuilds the situation at every ball of every completed chase
    3. Tests the model on matches it has never seen (split by match)
    4. Retrains on all matches and saves win_model.pkl, replays.csv.gz and metrics.json
"""
import csv
import glob
import io
import json
import os
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://cricsheet.org/downloads/ipl_csv2.zip"
DATA_DIR = "ipl_data"

TEAM_FIX = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

FEATURES = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]
# Common-sense rules the model must follow:
# more runs left -> lower chance, more balls/wickets left -> higher chance, etc.
MONOTONIC = [-1, 1, 1, 0, 1, -1]
REPLAY_SEASONS = 2


def make_models():
    """Two candidates; the one with the better score on unseen matches is kept."""
    return {
        "Gradient boosting": HistGradientBoostingClassifier(
            monotonic_cst=MONOTONIC, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0, random_state=42),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }


def download_data():
    if glob.glob(os.path.join(DATA_DIR, "*.csv")):
        return
    print("Downloading IPL data from Cricsheet...")
    with urllib.request.urlopen(DATA_URL) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR)


def read_info(path):
    """Read the winner and result method from a Cricsheet *_info.csv file."""
    info = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 3 and row[0] == "info" and row[1] in ("winner", "method", "outcome"):
                    info[row[1]] = row[2]
    return info


def load_data():
    files = sorted(
        f for f in glob.glob(os.path.join(DATA_DIR, "*.csv"))
        if os.path.basename(f).split(".")[0].isdigit()
    )
    balls = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)
    for col in ["batting_team", "bowling_team"]:
        balls[col] = balls[col].replace(TEAM_FIX)

    info = {}
    for f in files:
        match_id = int(os.path.basename(f).split(".")[0])
        info[match_id] = read_info(f[:-4] + "_info.csv")
    print(f"Loaded {len(files)} matches, {len(balls):,} balls")
    return balls, info


def add_features(df):
    df["runs_left"] = df["target"] - df["score"]
    df["balls_left"] = 120 - df["balls_bowled"]
    df["wickets_left"] = 10 - df["wickets"]
    df["crr"] = df["score"] * 6 / df["balls_bowled"].clip(lower=1)
    df["rrr"] = (df["runs_left"] * 6 / df["balls_left"].clip(lower=1)).clip(upper=36)
    return df


def build_chases(balls, info):
    """One row per ball of every chase with a clear result (no rain-rule matches)."""
    balls = balls[balls["innings"].isin([1, 2])].copy()
    balls["total_runs"] = balls["runs_off_bat"] + balls["extras"]
    balls["is_wicket"] = balls["player_dismissed"].notna().astype(int)

    first_total = balls[balls["innings"] == 1].groupby("match_id")["total_runs"].sum()

    def usable(m):
        i = info.get(m, {})
        return bool(i.get("winner")) and "method" not in i

    chase = balls[balls["innings"] == 2].copy()
    chase = chase[chase["match_id"].map(usable)]
    chase["target"] = chase["match_id"].map(first_total) + 1

    over = chase["ball"].astype(int)
    ball_in_over = ((chase["ball"] - over) * 10).round().clip(upper=6)
    chase["balls_bowled"] = over * 6 + ball_in_over

    g = chase.groupby("match_id")
    chase["score"] = g["total_runs"].cumsum()
    chase["wickets"] = g["is_wicket"].cumsum()
    chase = add_features(chase)

    winner = chase["match_id"].map(lambda m: TEAM_FIX.get(info[m]["winner"], info[m]["winner"]))
    chase["won"] = (chase["batting_team"] == winner).astype(int)
    chase["winner"] = winner

    # Only "live" situations are uncertain; finished states are decided by rules
    live = chase[(chase["runs_left"] > 0) & (chase["balls_left"] > 0) & (chase["wickets_left"] > 0)]
    return chase, live


def evaluate(live):
    X, y, groups = live[FEATURES], live["won"], live["match_id"]
    tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups))
    y_te = y.iloc[te]
    overs_done = ((120 - X.iloc[te]["balls_left"]) // 6).values

    results = {}
    for name, model in make_models().items():
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[te])[:, 1]
        stages = {}
        for stage, lo, hi in [("overs_0_6", 0, 6), ("overs_6_15", 6, 15), ("overs_15_20", 15, 20)]:
            mask = (overs_done >= lo) & (overs_done < hi)
            stages[stage] = round(float(accuracy_score(y_te[mask], p[mask] >= 0.5)), 3)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_te, p >= 0.5)), 3),
            "brier": round(float(brier_score_loss(y_te, p)), 3),
            "log_loss": round(float(log_loss(y_te, p)), 3),
            "accuracy_by_stage": stages,
        }

    best = min(results, key=lambda n: results[n]["brier"])
    metrics = {
        "matches": int(live["match_id"].nunique()),
        "test_matches": int(groups.iloc[te].nunique()),
        "model": best,
        **results[best],
        "all_models": results,
    }
    print(json.dumps(metrics, indent=2))
    return metrics


def build_replays(balls, chase, model):
    """Ball-by-ball win probability for every chase in the latest seasons."""
    years = pd.to_datetime(balls.groupby("match_id")["start_date"].first()).dt.year
    recent = years[years >= years.max() - REPLAY_SEASONS + 1].index
    rep = chase[chase["match_id"].isin(recent)].copy()

    p = np.full(len(rep), np.nan)
    p[(rep["runs_left"] <= 0).values] = 1.0
    lost = ((rep["runs_left"] > 0) & ((rep["wickets_left"] <= 0) | (rep["balls_left"] <= 0))).values
    p[lost] = 0.0
    todo = np.isnan(p)
    if todo.any():
        p[todo] = model.predict_proba(rep.loc[todo, FEATURES])[:, 1]
    rep["win_prob"] = p

    # Add the starting point (0 overs) for each chase
    starts = rep.groupby("match_id").first().reset_index()
    starts[["score", "wickets", "balls_bowled"]] = 0
    starts = add_features(starts)
    starts["win_prob"] = model.predict_proba(starts[FEATURES])[:, 1]
    rep = pd.concat([starts, rep], ignore_index=True)

    dates = balls.groupby("match_id")["start_date"].first()
    rep["date"] = rep["match_id"].map(dates)
    rep["over"] = (rep["balls_bowled"] // 6 + (rep["balls_bowled"] % 6) / 10).round(1)
    rep["match"] = (rep["batting_team"] + " chasing " + rep["target"].astype(int).astype(str)
                    + " vs " + rep["bowling_team"] + " · " + rep["date"].astype(str))
    rep = rep.sort_values(["date", "match_id", "balls_bowled"])
    cols = ["match", "date", "batting_team", "bowling_team", "winner", "target",
            "balls_bowled", "over", "score", "wickets", "win_prob"]
    return rep[cols].round({"win_prob": 3})


def main():
    download_data()
    balls, info = load_data()
    chase, live = build_chases(balls, info)

    metrics = evaluate(live)

    model = make_models()[metrics["model"]]
    model.fit(live[FEATURES], live["won"])
    joblib.dump({"model": model, "features": FEATURES}, "win_model.pkl")

    build_replays(balls, chase, model).to_csv("replays.csv.gz", index=False)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved win_model.pkl, replays.csv.gz, metrics.json")


if __name__ == "__main__":
    main()
