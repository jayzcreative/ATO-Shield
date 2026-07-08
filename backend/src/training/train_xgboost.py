import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,roc_auc_score,average_precision_score,
    precision_recall_curve
)
import xgboost as xgb
import joblib
from pathlib import Path

def train_xgboost_model(df:pd.DataFrame):
    X=df.drop(columns=['isFraud','isFlaggedFraud'])
    y=df['isFraud']

    # Stratified split preserves the fraud ratio in both train and test sets
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.2,stratify=y,random_state=42
    )

    # Calculate class imbalance ratio for scale_pos_weight
    neg,pos=np.bincount(y_train)
    scale_pos_weight=neg/pos
    print(f"Class balance -> negative: {neg},positive: {pos} ,scale_pos_weight:{scale_pos_weight}")

    model=xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1
    
    )

    model.fit(X_train,y_train)

    # Predict probabilities (not just hard labels) — needed for calibration + tiering late
    y_proba=model.predict_proba(X_test)[:,1]
    y_pred=model.predict(X_test)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))

    print("ROC-AUC:", roc_auc_score(y_test, y_proba))
    print("PR-AUC (average precision):", average_precision_score(y_test, y_proba))

    return model, X_test, y_test, y_proba

if __name__ == "__main__":
    df = pd.read_csv("data/processed/paysim_with_anomaly_score.csv")

    model, X_test, y_test, y_proba = train_xgboost_model(df)

    Path("src/models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, "src/models/xgboost_model.joblib")
    print("\nSaved model to src/models/xgboost_model.joblib")

    # Save test set predictions for use in calibration + evaluation scripts
    results = X_test.copy()
    results["isFraud"] = y_test
    results["fraud_proba"] = y_proba
    results.to_csv("data/processed/xgboost_test_predictions.csv", index=False)
    print("Saved test predictions to data/processed/xgboost_test_predictions.csv")