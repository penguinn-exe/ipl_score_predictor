import os
import pytest
import pandas as pd
import numpy as np

from src.predict import IPLPredictor
from src.data_processing import PRIMARY_TEAMS

@pytest.fixture
def predictor():
    return IPLPredictor(models_dir='models')

def test_dataset_files_exist():
    assert os.path.exists('data/processed/score_prediction_dataset.csv')
    assert os.path.exists('data/processed/winner_classification_dataset.csv')
    
def test_score_dataset_validity():
    df = pd.read_csv('data/processed/score_prediction_dataset.csv')
    assert len(df) > 1000
    assert 'final_score' in df.columns
    assert df['final_score'].min() > 0

def test_predict_score(predictor):
    batting_team = 'Chennai Super Kings'
    bowling_team = 'Mumbai Indians'
    venue = 'Wankhede Stadium, Mumbai'
    
    score = predictor.predict_score(
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue,
        current_score=85,
        wickets=2,
        overs=10.0,
        runs_last_5_overs=45,
        wickets_last_5_overs=1
    )
    
    assert isinstance(score, (int, np.integer))
    assert score >= 85
    assert score <= 300

def test_predict_winner(predictor):
    res = predictor.predict_winner(
        batting_team='Royal Challengers Bengaluru',
        bowling_team='Kolkata Knight Riders',
        venue='M Chinnaswamy Stadium, Bengaluru',
        toss_winner='Royal Challengers Bengaluru',
        toss_decision='field',
        innings=2,
        current_score=110,
        wickets=3,
        overs=12.0,
        runs_last_5_overs=48,
        wickets_last_5_overs=1,
        target_runs=175
    )
    
    assert 'batting_win_probability' in res
    assert 'bowling_win_probability' in res
    assert round(res['batting_win_probability'] + res['bowling_win_probability'], 1) == 100.0
