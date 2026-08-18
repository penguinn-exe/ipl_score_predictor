import os
import joblib
import pandas as pd
import numpy as np

class IPLPredictor:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.score_preprocessor = joblib.load(os.path.join(models_dir, 'score_preprocessor.joblib'))
        self.winner_preprocessor = joblib.load(os.path.join(models_dir, 'winner_preprocessor.joblib'))
        
        # Load best models
        self.best_score_model = joblib.load(os.path.join(models_dir, 'best_score_model.joblib'))
        self.best_winner_model = joblib.load(os.path.join(models_dir, 'best_winner_model.joblib'))
        
    def predict_score(self, batting_team, bowling_team, venue, current_score, wickets, overs,
                      runs_last_5_overs, wickets_last_5_overs):
        """Predict total 1st innings score for batting team."""
        legal_balls = int(round(overs * 6))
        balls_remaining = max(0, 120 - legal_balls)
        crr = (current_score / legal_balls * 6.0) if legal_balls > 0 else 0.0
        
        input_data = pd.DataFrame([{
            'current_score': float(current_score),
            'wickets': int(wickets),
            'overs': float(overs),
            'balls_remaining': int(balls_remaining),
            'runs_last_5_overs': float(runs_last_5_overs),
            'wickets_last_5_overs': float(wickets_last_5_overs),
            'current_run_rate': float(crr),
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'venue': venue
        }])
        
        transformed = self.score_preprocessor.transform(input_data)
        predicted_score = self.best_score_model.predict(transformed)[0]
        return max(current_score, int(round(predicted_score)))

    def predict_winner(self, batting_team, bowling_team, venue, toss_winner, toss_decision,
                       innings, current_score, wickets, overs, runs_last_5_overs, wickets_last_5_overs,
                       target_runs=0):
        """Predict match winner probabilities."""
        legal_balls = int(round(overs * 6))
        balls_remaining = max(0, 120 - legal_balls)
        crr = (current_score / legal_balls * 6.0) if legal_balls > 0 else 0.0
        
        input_data = pd.DataFrame([{
            'innings': int(innings),
            'current_score': float(current_score),
            'wickets': int(wickets),
            'overs': float(overs),
            'balls_remaining': int(balls_remaining),
            'runs_last_5_overs': float(runs_last_5_overs),
            'wickets_last_5_overs': float(wickets_last_5_overs),
            'current_run_rate': float(crr),
            'target_runs': float(target_runs),
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'venue': venue,
            'toss_winner': toss_winner,
            'toss_decision': toss_decision
        }])
        
        transformed = self.winner_preprocessor.transform(input_data)
        
        if hasattr(self.best_winner_model, 'predict_proba'):
            prob = self.best_winner_model.predict_proba(transformed)[0][1]
        elif hasattr(self.best_winner_model, 'decision_function'):
            decision = self.best_winner_model.decision_function(transformed)[0]
            prob = float(1 / (1 + np.exp(-decision)))
        else:
            pred = self.best_winner_model.predict(transformed)[0]
            prob = float(pred)
            
        batting_win_prob = round(float(prob * 100), 2)
        bowling_win_prob = round(100.0 - batting_win_prob, 2)
        
        return {
            'batting_team': batting_team,
            'batting_win_probability': batting_win_prob,
            'bowling_team': bowling_team,
            'bowling_win_probability': bowling_win_prob
        }
