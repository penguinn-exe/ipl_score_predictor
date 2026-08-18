import os
import time
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.svm import LinearSVR, LinearSVC
from xgboost import XGBRegressor, XGBClassifier

from src.data_processing import get_score_preprocessor, get_winner_preprocessor
from src.models import (
    train_pytorch_regressor, train_pytorch_classifier,
    predict_pytorch_regressor, predict_pytorch_classifier,
    torch
)

def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # Custom accuracy metric: percentage of predictions within 10 runs
    within_10 = np.mean(np.abs(y_true - y_pred) <= 10.0) * 100
    return {
        'MAE': float(round(mae, 4)),
        'RMSE': float(round(rmse, 4)),
        'R2_Score': float(round(r2, 4)),
        'Accuracy_within_10_runs': float(round(within_10, 2))
    }

def evaluate_classification(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    return {
        'Accuracy': float(round(acc, 2)),
        'Precision': float(round(prec, 4)),
        'Recall': float(round(rec, 4)),
        'F1_Score': float(round(f1, 4)),
        'ROC_AUC': float(round(auc, 4))
    }

def train_score_models(processed_dir='data/processed', models_dir='models'):
    os.makedirs(models_dir, exist_ok=True)
    score_csv = os.path.join(processed_dir, 'score_prediction_dataset.csv')
    df = pd.read_csv(score_csv)
    
    print(f"\n==========================================")
    print(f"TRAINING SCORE PREDICTION MODELS ({len(df)} samples)")
    print(f"==========================================")
    
    preprocessor, num_cols, cat_cols = get_score_preprocessor()
    X = df[num_cols + cat_cols]
    y = df['final_score'].values
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    joblib.dump(preprocessor, os.path.join(models_dir, 'score_preprocessor.joblib'))
    
    regressors = {
        'Random_Forest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        'Decision_Tree': DecisionTreeRegressor(max_depth=12, random_state=42),
        'SVM': LinearSVR(max_iter=2000, random_state=42, dual='auto'),
        'Neural_Network_MLP': MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=20, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=150, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1)
    }
    
    score_results = {}
    best_model_name = None
    best_r2 = -1.0
    best_model = None
    
    for name, model in regressors.items():
        print(f"Training {name} Regressor...")
        t0 = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        train_time = time.time() - t0
        
        metrics = evaluate_regression(y_test, preds)
        metrics['Train_Time_Sec'] = round(train_time, 2)
        score_results[name] = metrics
        print(f" -> {name}: R2={metrics['R2_Score']}, MAE={metrics['MAE']}, Accuracy={metrics['Accuracy_within_10_runs']}%")
        
        joblib.dump(model, os.path.join(models_dir, f'score_{name.lower()}.joblib'))
        
        if metrics['R2_Score'] > best_r2:
            best_r2 = metrics['R2_Score']
            best_model_name = name
            best_model = model

    print("\nTraining PyTorch Neural Network Regressor...")
    t0 = time.time()
    pytorch_score_net, device = train_pytorch_regressor(X_train, y_train, epochs=25, batch_size=256)
    pt_preds = predict_pytorch_regressor(pytorch_score_net, device, X_test)
    train_time = time.time() - t0
    
    pt_metrics = evaluate_regression(y_test, pt_preds)
    pt_metrics['Train_Time_Sec'] = round(train_time, 2)
    score_results['PyTorch_Neural_Network'] = pt_metrics
    print(f" -> PyTorch_Neural_Network: R2={pt_metrics['R2_Score']}, MAE={pt_metrics['MAE']}, Accuracy={pt_metrics['Accuracy_within_10_runs']}%")
    
    torch.save(pytorch_score_net.state_dict(), os.path.join(models_dir, 'score_pytorch_net.pt'))
    
    # Save default primary model for score prediction
    joblib.dump(best_model, os.path.join(models_dir, 'best_score_model.joblib'))
    
    with open(os.path.join(models_dir, 'score_results.json'), 'w') as f:
        json.dump(score_results, f, indent=4)
        
    return score_results

def train_winner_models(processed_dir='data/processed', models_dir='models'):
    os.makedirs(models_dir, exist_ok=True)
    winner_csv = os.path.join(processed_dir, 'winner_classification_dataset.csv')
    df = pd.read_csv(winner_csv)
    
    print(f"\n==========================================")
    print(f"TRAINING WINNER CLASSIFICATION MODELS ({len(df)} samples)")
    print(f"==========================================")
    
    preprocessor, num_cols, cat_cols = get_winner_preprocessor()
    X = df[num_cols + cat_cols]
    y = df['is_winner'].values
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    joblib.dump(preprocessor, os.path.join(models_dir, 'winner_preprocessor.joblib'))
    
    classifiers = {
        'Random_Forest': RandomForestClassifier(n_estimators=120, max_depth=16, random_state=42, n_jobs=-1),
        'Decision_Tree': DecisionTreeClassifier(max_depth=12, random_state=42),
        'SVM': LinearSVC(max_iter=2000, random_state=42, dual='auto'),
        'Neural_Network_MLP': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=20, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1)
    }
    
    winner_results = {}
    best_model_name = None
    best_acc = -1.0
    best_model = None
    
    for name, model in classifiers.items():
        print(f"Training {name} Classifier...")
        t0 = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        probs = None
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            decision = model.decision_function(X_test)
            probs = 1 / (1 + np.exp(-decision))
            
        train_time = time.time() - t0
        metrics = evaluate_classification(y_test, preds, probs)
        metrics['Train_Time_Sec'] = round(train_time, 2)
        winner_results[name] = metrics
        print(f" -> {name}: Accuracy={metrics['Accuracy']}%, F1={metrics['F1_Score']}, ROC_AUC={metrics['ROC_AUC']}")
        
        joblib.dump(model, os.path.join(models_dir, f'winner_{name.lower()}.joblib'))
        
        if metrics['Accuracy'] > best_acc:
            best_acc = metrics['Accuracy']
            best_model_name = name
            best_model = model

    print("\nTraining PyTorch Neural Network Classifier...")
    t0 = time.time()
    pytorch_winner_net, device = train_pytorch_classifier(X_train, y_train, epochs=25, batch_size=256)
    pt_preds, pt_probs = predict_pytorch_classifier(pytorch_winner_net, device, X_test)
    train_time = time.time() - t0
    
    pt_metrics = evaluate_classification(y_test, pt_preds, pt_probs)
    pt_metrics['Train_Time_Sec'] = round(train_time, 2)
    winner_results['PyTorch_Neural_Network'] = pt_metrics
    print(f" -> PyTorch_Neural_Network: Accuracy={pt_metrics['Accuracy']}%, F1={pt_metrics['F1_Score']}, ROC_AUC={pt_metrics['ROC_AUC']}")
    
    torch.save(pytorch_winner_net.state_dict(), os.path.join(models_dir, 'winner_pytorch_net.pt'))
    
    # Save default primary model for winner classification
    joblib.dump(best_model, os.path.join(models_dir, 'best_winner_model.joblib'))
    
    with open(os.path.join(models_dir, 'winner_results.json'), 'w') as f:
        json.dump(winner_results, f, indent=4)
        
    return winner_results

if __name__ == '__main__':
    train_score_models()
    train_winner_models()
