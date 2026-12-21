import json
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏")

TEAMS = [
    "Chennai Super Kings", "Delhi Capitals", "Gujarat Titans",
    "Kolkata Knight Riders", "Lucknow Super Giants", "Mumbai Indians",
    "Punjab Kings", "Rajasthan Royals", "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]


@st.cache_resource
def load_model():
    return joblib.load("win_model.pkl")


@st.cache_data
def load_replays():
    return pd.read_csv("replays.csv.gz")


def load_metrics():
    if os.path.exists("metrics.json"):
        with open("metrics.json") as f:
            return json.load(f)
    return None


bundle = load_model()
model, FEATURES = bundle["model"], bundle["features"]


def win_prob(target, score, wickets, balls_bowled):
    """Chance that the chasing team wins from this situation."""
    runs_left = target - score
    balls_left = 120 - balls_bowled
    wickets_left = 10 - wickets
    if runs_left <= 0:
        return 1.0
    if wickets_left <= 0 or balls_left <= 0:
        return 0.0
    crr = score * 6 / max(balls_bowled, 1)
    rrr = min(runs_left * 6 / balls_left, 36)
    row = pd.DataFrame([[runs_left, balls_left, wickets_left, target, crr, rrr]], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


st.title("🏏 IPL Win Predictor")
st.write("Live win probability for the team chasing in the second innings.")

live_tab, replay_tab = st.tabs(["🎯 Live chase", "📈 Replay a real match"])

with live_tab:
    c1, c2 = st.columns(2)
    batting = c1.selectbox("Chasing team", TEAMS)
    bowling = c2.selectbox("Defending team", [t for t in TEAMS if t != batting])

    first_innings = st.number_input("First-innings total", min_value=50, max_value=300, value=180)
    target = first_innings + 1

    c3, c4 = st.columns(2)
    overs = c3.number_input("Overs completed", min_value=0, max_value=19, value=10)
    balls = c4.number_input("Balls in current over", min_value=0, max_value=5, value=0,
                            help="0 to 5. After 6 balls the over is complete.")

    c5, c6 = st.columns(2)
    score = c5.number_input("Current score", min_value=0, max_value=target - 1, value=min(90, target - 1))
    wickets = c6.number_input("Wickets fallen", min_value=0, max_value=9, value=2)

    balls_bowled = overs * 6 + balls
    balls_left = 120 - balls_bowled
    runs_left = target - score
    p = win_prob(target, score, wickets, balls_bowled)

    st.subheader(f"{batting} need {runs_left} from {balls_left} ball{'s' if balls_left != 1 else ''}")
    st.caption(f"Required run rate {runs_left * 6 / balls_left:.2f} · "
               f"Current run rate {score * 6 / max(balls_bowled, 1):.2f} · "
               f"{10 - wickets} wickets left")

    m1, m2 = st.columns(2)
    m1.metric(batting, f"{p:.0%}")
    m2.metric(bowling, f"{1 - p:.0%}")
    st.progress(p)

    if balls_left >= 6:
        st.markdown("**How the next over could swing it** (if no wicket falls)")
        swing = pd.DataFrame({
            "Runs in next over": range(0, 25),
            f"{batting} win %": [
                round(100 * win_prob(target, score + r, wickets, balls_bowled + 6), 1)
                for r in range(0, 25)
            ],
        }).set_index("Runs in next over")
        st.line_chart(swing)

with replay_tab:
    replays = load_replays()
    matches = replays["match"].drop_duplicates().tolist()[::-1]
    choice = st.selectbox("Pick a recent IPL chase", matches)
    m = replays[replays["match"] == choice].sort_values("balls_bowled")

    chasing = m["batting_team"].iloc[0]
    winner = m["winner"].iloc[0]
    last = m.iloc[-1]

    chart = pd.DataFrame({
        "Over": m["balls_bowled"] / 6,
        f"{chasing} win %": (m["win_prob"] * 100).round(1),
    }).set_index("Over")
    st.line_chart(chart)

    turning = m.iloc[1:].assign(change=m["win_prob"].diff().abs()).nlargest(1, "change").iloc[0]
    st.write(f"**Result:** {winner} won. {chasing} finished on "
             f"{int(last['score'])}/{int(last['wickets'])} chasing {int(last['target'])}.")
    st.write(f"**Biggest swing:** over {turning['over']}, when {chasing}'s chance moved to "
             f"{turning['win_prob']:.0%} at {int(turning['score'])}/{int(turning['wickets'])}.")

metrics = load_metrics()
if metrics:
    st.divider()
    st.caption(f"Tested on {metrics['test_matches']} matches the model never saw: "
               f"picks the winner {metrics['accuracy']:.0%} of the time "
               f"({metrics['model']}, Brier score {metrics['brier']}).")
