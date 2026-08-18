import os
import json
import streamlit as st
import pandas as pd
import numpy as np

from src.predict import IPLPredictor
from src.data_processing import PRIMARY_TEAMS

st.set_page_config(
    page_title="IPL Predictor | Score & Winner Analytics",
    page_icon="🏏",
    layout="wide"
)

# Custom Monochrome CSS Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .stHeader {
        border-bottom: 1px solid #30363d;
        padding-bottom: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 1.25rem;
        text-align: center;
    }
    .metric-title {
        color: #8b949e;
        font-size: 0.875rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        color: #f0f6fc;
        font-size: 2.25rem;
        font-weight: 700;
    }
    .progress-bar-container {
        width: 100%;
        background-color: #21262d;
        border-radius: 4px;
        height: 24px;
        overflow: hidden;
        margin: 1rem 0;
    }
    .progress-bar-fill {
        height: 100%;
        background-color: #58a6ff;
        text-align: center;
        line-height: 24px;
        color: #ffffff;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return IPLPredictor()

predictor = load_predictor()

VENUES = [
    'Eden Gardens, Kolkata', 'M Chinnaswamy Stadium, Bengaluru',
    'MA Chidambaram Stadium, Chepauk, Chennai', 'Wankhede Stadium, Mumbai',
    'Arun Jaitley Stadium, Delhi', 'Rajiv Gandhi International Stadium, Hyderabad',
    'Narendra Modi Stadium, Ahmedabad', 'Punjab Cricket Association IS Bindra Stadium, Mohali',
    'Sawai Mansingh Stadium, Jaipur', 'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow'
]

st.title("IPL Score & Match Winner Predictor")
st.markdown("Machine learning analytics engine trained on 2008–2024 IPL match data.")

st.sidebar.header("Match Situation Configuration")

batting_team = st.sidebar.selectbox("Batting Team", PRIMARY_TEAMS, index=0)
bowling_teams_opts = [t for t in PRIMARY_TEAMS if t != batting_team]
bowling_team = st.sidebar.selectbox("Bowling Team", bowling_teams_opts, index=0)

venue = st.sidebar.selectbox("Venue", VENUES, index=0)
toss_winner = st.sidebar.selectbox("Toss Winner", [batting_team, bowling_team], index=0)
toss_decision = st.sidebar.selectbox("Toss Decision", ["field", "bat"], index=0)

innings = st.sidebar.radio("Innings", [1, 2], index=0)

col1, col2 = st.sidebar.columns(2)
with col1:
    current_score = st.number_input("Current Score", min_value=0, max_value=300, value=75)
    overs = st.number_input("Overs (e.g. 8.4)", min_value=5.0, max_value=19.5, value=10.0, step=0.1)
with col2:
    wickets = st.number_input("Wickets Fallen", min_value=0, max_value=9, value=2)
    runs_last_5 = st.number_input("Runs in Last 5 Overs", min_value=0, max_value=100, value=42)

wickets_last_5 = st.sidebar.number_input("Wickets in Last 5 Overs", min_value=0, max_value=5, value=1)

target_runs = 0
if innings == 2:
    target_runs = st.sidebar.number_input("Target Score (2nd Innings)", min_value=50, max_value=300, value=180)

tab1, tab2, tab3 = st.tabs(["Score Predictor", "Winner Classifier", "Model Benchmarks"])

with tab1:
    st.subheader("1st Innings Total Score Prediction")
    if st.button("Predict Score", type="primary"):
        predicted_score = predictor.predict_score(
            batting_team, bowling_team, venue, current_score, wickets, overs,
            runs_last_5, wickets_last_5
        )
        
        legal_balls = int(round(overs * 6))
        crr = round((current_score / legal_balls * 6.0), 2) if legal_balls > 0 else 0.0
        projected_rr = round((predicted_score / 20.0), 2)
        
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Final Score</div>
                <div class="metric-value">{predicted_score}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Current Run Rate</div>
                <div class="metric-value">{crr}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Projected Run Rate</div>
                <div class="metric-value">{projected_rr}</div>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.subheader("Match Win Probability")
    if st.button("Predict Match Winner", type="primary"):
        win_res = predictor.predict_winner(
            batting_team, bowling_team, venue, toss_winner, toss_decision,
            innings, current_score, wickets, overs, runs_last_5, wickets_last_5,
            target_runs
        )
        
        bat_prob = win_res['batting_win_probability']
        bowl_prob = win_res['bowling_win_probability']
        
        st.write(f"**{batting_team}**: {bat_prob}% Probability")
        st.markdown(f"""
        <div class="progress-bar-container">
            <div class="progress-bar-fill" style="width: {bat_prob}%;">{bat_prob}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.write(f"**{bowling_team}**: {bowl_prob}% Probability")

with tab3:
    st.subheader("Experimental Results & Benchmarks")
    
    score_json = "models/score_results.json"
    winner_json = "models/winner_results.json"
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("### Score Prediction Regressors")
        if os.path.exists(score_json):
            with open(score_json) as f:
                s_res = json.load(f)
            st.dataframe(pd.DataFrame(s_res).T)
            
    with col_b:
        st.markdown("### Winner Classification Models")
        if os.path.exists(winner_json):
            with open(winner_json) as f:
                w_res = json.load(f)
            st.dataframe(pd.DataFrame(w_res).T)
