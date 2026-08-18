"""
Exploratory Data Analysis (EDA) Script for IPL Dataset (2008–2024)
"""
import os
import pandas as pd
import numpy as np

def run_eda(data_dir='data/processed'):
    score_path = os.path.join(data_dir, 'score_prediction_dataset.csv')
    winner_path = os.path.join(data_dir, 'winner_classification_dataset.csv')
    
    if not os.path.exists(score_path) or not os.path.exists(winner_path):
        print("Data files not found.")
        return
        
    df_score = pd.read_csv(score_path)
    df_winner = pd.read_csv(winner_path)
    
    print("=== IPL SCORE PREDICTION DATASET SUMMARY ===")
    print(f"Total samples: {len(df_score)}")
    print(f"Features: {list(df_score.columns)}")
    print("\nTarget Variable (final_score) Stats:")
    print(df_score['final_score'].describe())
    
    print("\n=== IPL WINNER CLASSIFICATION DATASET SUMMARY ===")
    print(f"Total samples: {len(df_winner)}")
    print(f"Target Variable Distribution (is_winner):")
    print(df_winner['is_winner'].value_counts(normalize=True))
    
    print("\nTop 5 Venues by Match Count:")
    print(df_score['venue'].value_counts().head(5))

if __name__ == '__main__':
    run_eda()
