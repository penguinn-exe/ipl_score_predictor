import os
import glob
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

# Standardizing Franchise Team Names across 2008-2024 seasons
TEAM_MAPPING = {
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Royal Challengers Bengaluru': 'Royal Challengers Bengaluru',
    'Kings XI Punjab': 'Punjab Kings',
    'Punjab Kings': 'Punjab Kings',
    'Delhi Daredevils': 'Delhi Capitals',
    'Delhi Capitals': 'Delhi Capitals',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Sunrisers Hyderabad': 'Sunrisers Hyderabad',
    'Rising Pune Supergiant': 'Rising Pune Supergiants',
    'Rising Pune Supergiants': 'Rising Pune Supergiants',
    'Gujarat Lions': 'Gujarat Lions',
    'Pune Warriors': 'Pune Warriors',
    'Kochi Tuskers Kerala': 'Kochi Tuskers Kerala',
    'Chennai Super Kings': 'Chennai Super Kings',
    'Mumbai Indians': 'Mumbai Indians',
    'Kolkata Knight Riders': 'Kolkata Knight Riders',
    'Rajasthan Royals': 'Rajasthan Royals',
    'Gujarat Titans': 'Gujarat Titans',
    'Lucknow Super Giants': 'Lucknow Super Giants',
}

PRIMARY_TEAMS = [
    'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans',
    'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians',
    'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad'
]

def standardize_name(name):
    if pd.isna(name):
        return 'Unknown'
    name = str(name).strip()
    return TEAM_MAPPING.get(name, name)

def parse_info_file(filepath):
    """Parse key-value pair metadata from Cricsheet _info.csv files."""
    info_dict = {}
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3 and parts[0] == 'info':
                key = parts[1].strip()
                val = parts[2].strip().replace('"', '')
                if key == 'winner':
                    info_dict['winner'] = standardize_name(val)
                elif key == 'toss_winner':
                    info_dict['toss_winner'] = standardize_name(val)
                elif key == 'toss_decision':
                    info_dict['toss_decision'] = val
                elif key == 'venue':
                    info_dict['venue'] = val
                elif key == 'city':
                    info_dict['city'] = val
                elif key == 'season':
                    info_dict['season'] = val
    return info_dict

def process_raw_dataset(raw_dir='raw_cricsheet', output_dir='data/processed'):
    """Process raw ball-by-ball and info files into score and winner datasets."""
    os.makedirs(output_dir, exist_ok=True)
    
    csv_files = glob.glob(os.path.join(raw_dir, '*[0-9].csv'))
    print(f"Found {len(csv_files)} ball-by-ball CSV files.")
    
    score_records = []
    winner_records = []
    
    for ball_file in csv_files:
        info_file = ball_file.replace('.csv', '_info.csv')
        if not os.path.exists(info_file):
            continue
            
        info = parse_info_file(info_file)
        winner = info.get('winner', None)
        toss_winner = info.get('toss_winner', 'Unknown')
        toss_decision = info.get('toss_decision', 'field')
        match_venue = info.get('venue', 'Unknown')
        
        if not winner or winner not in PRIMARY_TEAMS:
            continue
            
        try:
            df_match = pd.read_csv(ball_file)
        except Exception:
            continue
            
        if df_match.empty or 'innings' not in df_match.columns:
            continue
            
        for innings_num, df_inn in df_match.groupby('innings'):
            if innings_num not in [1, 2]:
                continue
                
            batting_team = standardize_name(df_inn['batting_team'].iloc[0])
            bowling_team = standardize_name(df_inn['bowling_team'].iloc[0])
            
            if batting_team not in PRIMARY_TEAMS or bowling_team not in PRIMARY_TEAMS:
                continue
                
            df_inn = df_inn.sort_values(by=['ball']).reset_index(drop=True)
            
            # Calculate total innings final score & total wickets fallen
            total_runs = df_inn['runs_off_bat'].sum() + df_inn['extras'].sum()
            
            curr_runs = 0
            curr_wickets = 0
            legal_balls = 0
            
            recent_runs = []
            recent_wickets = []
            
            for idx, row in df_inn.iterrows():
                r_off_bat = row['runs_off_bat']
                extras = row['extras']
                wides = row.get('wides', 0)
                noballs = row.get('noballs', 0)
                wicket_type = row.get('wicket_type', np.nan)
                
                is_wide = pd.notna(wides) and wides > 0
                is_noball = pd.notna(noballs) and noballs > 0
                is_legal = not (is_wide or is_noball)
                
                runs_this_ball = r_off_bat + extras
                curr_runs += runs_this_ball
                
                is_wicket = 1 if pd.notna(wicket_type) and str(wicket_type).strip() != '' else 0
                curr_wickets += is_wicket
                
                recent_runs.append(runs_this_ball)
                recent_wickets.append(is_wicket)
                
                if len(recent_runs) > 30:
                    recent_runs.pop(0)
                    recent_wickets.pop(0)
                    
                if is_legal:
                    legal_balls += 1
                    
                overs = legal_balls / 6.0
                balls_remaining = max(0, 120 - legal_balls)
                
                # Extract state after powerplay (overs >= 5.0) and before match end
                if 5.0 <= overs <= 19.5 and legal_balls >= 30:
                    runs_last_5 = sum(recent_runs)
                    wickets_last_5 = sum(recent_wickets)
                    crr = (curr_runs / legal_balls) * 6.0 if legal_balls > 0 else 0.0
                    
                    is_batting_winner = 1 if batting_team == winner else 0
                    
                    if innings_num == 1:
                        score_records.append({
                            'batting_team': batting_team,
                            'bowling_team': bowling_team,
                            'venue': match_venue,
                            'current_score': curr_runs,
                            'wickets': curr_wickets,
                            'overs': overs,
                            'legal_balls': legal_balls,
                            'balls_remaining': balls_remaining,
                            'runs_last_5_overs': runs_last_5,
                            'wickets_last_5_overs': wickets_last_5,
                            'current_run_rate': crr,
                            'final_score': total_runs
                        })
                        
                    winner_records.append({
                        'batting_team': batting_team,
                        'bowling_team': bowling_team,
                        'venue': match_venue,
                        'toss_winner': toss_winner,
                        'toss_decision': toss_decision,
                        'innings': innings_num,
                        'current_score': curr_runs,
                        'wickets': curr_wickets,
                        'overs': overs,
                        'balls_remaining': balls_remaining,
                        'runs_last_5_overs': runs_last_5,
                        'wickets_last_5_overs': wickets_last_5,
                        'current_run_rate': crr,
                        'target_runs': total_runs if innings_num == 2 else 0,
                        'is_winner': is_batting_winner
                    })

    df_score = pd.DataFrame(score_records)
    df_winner = pd.DataFrame(winner_records)
    
    print(f"Processed Score Dataset shape: {df_score.shape}")
    print(f"Processed Winner Dataset shape: {df_winner.shape}")
    
    score_path = os.path.join(output_dir, 'score_prediction_dataset.csv')
    winner_path = os.path.join(output_dir, 'winner_classification_dataset.csv')
    
    df_score.to_csv(score_path, index=False)
    df_winner.to_csv(winner_path, index=False)
    
    return df_score, df_winner

def get_score_preprocessor():
    """Create Scikit-Learn preprocessor column transformer for score prediction."""
    cat_features = ['batting_team', 'bowling_team', 'venue']
    num_features = [
        'current_score', 'wickets', 'overs', 'balls_remaining',
        'runs_last_5_overs', 'wickets_last_5_overs', 'current_run_rate'
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
        ]
    )
    return preprocessor, num_features, cat_features

def get_winner_preprocessor():
    """Create Scikit-Learn preprocessor column transformer for winner classification."""
    cat_features = ['batting_team', 'bowling_team', 'venue', 'toss_winner', 'toss_decision']
    num_features = [
        'innings', 'current_score', 'wickets', 'overs', 'balls_remaining',
        'runs_last_5_overs', 'wickets_last_5_overs', 'current_run_rate', 'target_runs'
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
        ]
    )
    return preprocessor, num_features, cat_features

if __name__ == '__main__':
    process_raw_dataset()
