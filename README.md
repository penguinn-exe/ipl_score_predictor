# IPL Score Prediction and Match Winner Classification

An end-to-end Machine Learning and Deep Learning system designed to predict first-innings scores and match winner probabilities for Indian Premier League (IPL) cricket matches using historical ball-by-ball match data from 2008 through 2024.

---

## Overview

This repository contains data ingestion pipelines, feature engineering workflows, predictive model architectures, evaluation benchmarks, and an interactive Streamlit web dashboard. The models are trained on 1,243 IPL matches spanning 17 seasons, enabling real-time match state evaluations and score projections.

Key Capabilities:
- First-Innings Total Score Prediction (Regression)
- Real-Time Match Winner & Probability Estimation (Classification)
- Automated Preprocessing & Feature Encoding Pipeline
- Multi-Model Benchmarking (Random Forest, SVM, Decision Tree, Neural Networks, XGBoost)
- Interactive Web Interface via Streamlit

---

## Dataset & Feature Engineering

### Data Source
Historical ball-by-ball delivery logs and match metadata from 2008 to 2024 (1,243 official T20 matches).

### Preprocessing & Feature Pipeline
Franchise names across historical seasons are standardized (e.g., Delhi Daredevils to Delhi Capitals, Kings XI Punjab to Punjab Kings, Royal Challengers Bangalore to Royal Challengers Bengaluru).

Features calculated at each match state (overs 5.0 to 19.5):
- Match Context: Batting Team, Bowling Team, Venue, Toss Winner, Toss Decision.
- Current Inning State: Current Runs, Wickets Fallen, Overs Completed, Legal Balls Bowled, Balls Remaining.
- Dynamic Indicators: Current Run Rate (CRR), Required Run Rate (RRR for 2nd innings), Runs in Last 5 Overs (30 legal balls), Wickets in Last 5 Overs.
- Target Variable (Score): Final First-Innings Total Score.
- Target Variable (Winner): Binary Match Result (1 if Batting Team wins, 0 otherwise).

Categorical variables are encoded using Scikit-learn `OneHotEncoder` with unknown handling. Continuous numerical variables are normalized using `StandardScaler`.

---

## Model Architectures & Experimental Benchmarks

Multiple regression and classification models were trained and tuned using 80/20 train-test splits.

### Score Prediction (Regression Models)

| Model Architecture | R2 Score | MAE (Runs) | RMSE (Runs) | Accuracy (Within 10 Runs) |
| :--- | :--- | :--- | :--- | :--- |
| XGBoost Regressor | 0.8923 | 7.76 | 10.82 | 72.73% |
| PyTorch Neural Network | 0.8732 | 8.86 | 11.74 | 66.45% |
| Random Forest Regressor | 0.8715 | 8.35 | 11.82 | 69.60% |
| Neural Network (MLP) | 0.8504 | 9.29 | 12.75 | 65.14% |
| Decision Tree Regressor | 0.7808 | 10.70 | 15.42 | 60.60% |
| Linear SVM Regressor | 0.6919 | 13.57 | 18.27 | 49.43% |

### Winner Classification (Classification Models)

| Model Architecture | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Neural Network (MLP) | 98.71% | 0.9880 | 0.9859 | 0.9869 | 0.9992 |
| PyTorch Neural Network | 97.93% | 0.9785 | 0.9791 | 0.9788 | 0.9986 |
| XGBoost Classifier | 93.34% | 0.9320 | 0.9310 | 0.9315 | 0.9849 |
| Random Forest Classifier | 91.06% | 0.9124 | 0.9062 | 0.9093 | 0.9754 |
| Decision Tree Classifier | 79.32% | 0.7950 | 0.7881 | 0.7915 | 0.8801 |
| Linear SVM Classifier | 67.98% | 0.6820 | 0.6687 | 0.6753 | 0.7453 |

---

## Project Structure

```
ipl_score_predictor/
├── app.py                      # Streamlit interactive application
├── requirements.txt            # Environment dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git tracking exclusions
├── data/
│   └── processed/              # Cleaned score and winner tabular datasets
├── models/                     # Saved preprocessors, joblib models, and PyTorch checkpoints
├── src/
│   ├── __init__.py
│   ├── data_processing.py      # Ingestion, team mapping, and feature engineering
│   ├── models.py               # PyTorch neural network definitions
│   ├── train.py                # Model training, hyperparameter tuning, and evaluation
│   └── predict.py              # High-level inference API
├── notebooks/
│   └── eda.py                  # Exploratory data analysis scripts
└── tests/
    └── test_pipeline.py        # Automated test suite
```

---

## Installation & Setup

### 1. Clone Repository
```bash
git clone git@github.com:penguinn-exe/ipl_score_predictor.git
cd ipl_score_predictor
```

### 2. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Ingestion & Model Training (Optional)
```bash
PYTHONPATH=. python3 src/data_processing.py
PYTHONPATH=. python3 src/train.py
```

### 4. Run Automated Test Suite
```bash
PYTHONPATH=. pytest tests/
```

### 5. Launch Interactive Web Application
```bash
streamlit run app.py
```

---

## License

MIT License. Free for research, education, and personal deployment.
