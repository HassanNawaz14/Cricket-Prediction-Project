import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# --- Load models (each is a tuple: (model, training_columns)) ---
batting_poisson, bat_cols = joblib.load(MODELS_DIR/"pak_batting_poisson.pkl")
bowling_poisson, bowl_cols = joblib.load(MODELS_DIR/"pak_bowling_poisson.pkl")
team_logistic, team_cols = joblib.load(MODELS_DIR/"pak_team_logistic.pkl")

# Optional XGBoost models
try:
    batting_xgb, bat_cols_xgb = joblib.load(MODELS_DIR/"pak_batting_xgb.pkl")
    bowling_xgb, bowl_cols_xgb = joblib.load(MODELS_DIR/"pak_bowling_xgb.pkl")
    team_xgb, team_cols_xgb = joblib.load(MODELS_DIR/"pak_team_xgb.pkl")
except:
    batting_xgb = bowling_xgb = team_xgb = None
    bat_cols_xgb = bowl_cols_xgb = team_cols_xgb = None

# --- UI ---
st.title("🏏 Pakistan Cricket Prediction Dashboard")

mode = st.sidebar.radio(
    "Choose Prediction Mode:",
    ["Player Runs", "Bowler Wickets", "Team Win Probability"]
)

# --- Player Runs Mode ---
if mode == "Player Runs":
    st.header("Predict Runs for a Batsman")

    player = st.text_input("Player Name", "Babar Azam")
    opponent = st.selectbox("Opponent Team", ["India","Australia","England","Sri Lanka","Bangladesh","Afghanistan"])
    venue = st.selectbox("Venue", ["Lahore","Karachi","Rawalpindi","Dubai","Sharjah"])
    balls = st.slider("Balls Faced", 1, 100, 20)
    dismissals = st.slider("Dismissals (0 or 1)", 0, 1, 0)
    runs_last5 = st.slider("Average Runs in Last 5 Matches", 0, 100, 30)

    X_input = pd.DataFrame({
        "venue":[venue],
        "opponent_team":[opponent],
        "balls":[balls],
        "dismissals":[dismissals],
        "runs_last5":[runs_last5]
    })

    # Encode + align columns
    X_input_enc = pd.get_dummies(X_input, columns=["venue","opponent_team"], drop_first=True)
    X_input_enc = X_input_enc.reindex(columns=bat_cols, fill_value=0)

    pred_poisson = batting_poisson.predict(X_input_enc)[0]
    st.write(f"**Predicted Runs (Poisson): {pred_poisson:.1f}**")

    if batting_xgb:
        X_input_enc = pd.get_dummies(X_input, columns=["venue","opponent_team"], drop_first=True)
        X_input_enc = X_input_enc.reindex(columns=bat_cols_xgb, fill_value=0)
        pred_xgb = batting_xgb.predict(X_input_enc)[0]
        st.write(f"**Predicted Runs (XGBoost): {pred_xgb:.1f}**")

# --- Bowler Wickets Mode ---
elif mode == "Bowler Wickets":
    st.header("Predict Wickets for a Bowler")

    player = st.text_input("Bowler Name", "Shaheen Afridi")
    opponent = st.selectbox("Opponent Team", ["India","Australia","England","Sri Lanka","Bangladesh","Afghanistan"])
    venue = st.selectbox("Venue", ["Lahore","Karachi","Rawalpindi","Dubai","Sharjah"])
    balls_bowled = st.slider("Balls Bowled", 1, 60, 24)
    runs_conceded = st.slider("Runs Conceded", 0, 100, 30)
    wickets_last5 = st.slider("Average Wickets in Last 5 Matches", 0, 5, 2)

    X_input = pd.DataFrame({
        "venue":[venue],
        "opponent_team":[opponent],
        "balls_bowled":[balls_bowled],
        "runs_conceded":[runs_conceded],
        "wickets_last5":[wickets_last5]
    })

    X_input_enc = pd.get_dummies(X_input, columns=["venue","opponent_team"], drop_first=True)
    X_input_enc = X_input_enc.reindex(columns=bowl_cols, fill_value=0)

    pred_poisson = bowling_poisson.predict(X_input_enc)[0]
    st.write(f"**Predicted Wickets (Poisson): {pred_poisson:.2f}**")

    if bowling_xgb:
        X_input_enc = pd.get_dummies(X_input, columns=["venue","opponent_team"], drop_first=True)
        X_input_enc = X_input_enc.reindex(columns=bowl_cols_xgb, fill_value=0)
        pred_xgb = bowling_xgb.predict(X_input_enc)[0]
        st.write(f"**Predicted Wickets (XGBoost): {pred_xgb:.2f}**")

# --- Team Win Probability Mode ---
else:
    st.header("Predict Pakistan Team Win Probability")

    opponent = st.selectbox("Opponent Team", ["India","Australia","England","Sri Lanka","Bangladesh","Afghanistan"])
    venue = st.selectbox("Venue", ["Lahore","Karachi","Rawalpindi","Dubai","Sharjah"])
    team_runs = st.slider("Team Runs", 0, 400, 250)
    team_wickets = st.slider("Team Wickets Lost", 0, 10, 5)
    run_rate = st.slider("Run Rate", 0.0, 12.0, 6.0)
    toss_winner = st.selectbox("Toss Winner", ["Pakistan","Opponent"])
    toss_decision = st.selectbox("Toss Decision", ["Bat","Field"])
    match_format = st.selectbox("Format", ["ODI","T20","Test"])

    X_input = pd.DataFrame({
        "venue":[venue],
        "team_runs":[team_runs],
        "team_wickets":[team_wickets],
        "run_rate":[run_rate],
        "toss_winner":[toss_winner],
        "toss_decision":[toss_decision],
        "format":[match_format]
    })

    X_input_enc = pd.get_dummies(X_input, columns=["venue","toss_winner","toss_decision","format"], drop_first=True)
    X_input_enc = X_input_enc.reindex(columns=team_cols, fill_value=0)

    pred_proba = team_logistic.predict_proba(X_input_enc)[0,1]
    st.write(f"**Win Probability (Logistic): {pred_proba*100:.1f}%**")

    if team_xgb:
        X_input_enc = pd.get_dummies(X_input, columns=["venue","toss_winner","toss_decision","format"], drop_first=True)
        X_input_enc = X_input_enc.reindex(columns=team_cols_xgb, fill_value=0)
        pred_proba_xgb = team_xgb.predict_proba(X_input_enc)[0,1]
        st.write(f"**Win Probability (XGBoost): {pred_proba_xgb*100:.1f}%**")
