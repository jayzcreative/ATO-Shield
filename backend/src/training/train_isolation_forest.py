import pandas as pd 
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
from pathlib import Path

def train_isolation_forest(df:pd.DataFrame,contamination:float=0.01):
    """
    Trains an Isolation Forest on transaction features (unsupervised, no label used).

    Args:
        df: engineered PaySim dataframe (no-leakage version)
        contamination: expected proportion of anomalies. We set this close to
            the real fraud rate (0.13%) but slightly higher to give the model
            some margin, since not all fraud looks anomalous and not all
            anomalies are fraud.
    """
    # Drop label columns — Isolation Forest never sees these during fit
    feature_df = df.drop(columns=["isFraud", "isFlaggedFraud"])
    
    model=IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=1
    )

    model.fit(feature_df)

    # decision_function: higher = more normal, lower = more anomalous
    # We flip sign so higher = more anomalous, which is more intuitive as a feature
    raw_scores=model.decision_function(feature_df)
    anomaly_score=-raw_scores

    return model,anomaly_score
    
if __name__=='__main__':
    df=pd.read_csv('data/processed/paysim_no_leakage.csv')

    model,anomaly_score=train_isolation_forest(df)

    df['anomaly_score']=anomaly_score

    print('Anomaly score stats:')
    print(df['anomaly_score'].describe())

    print('\n Mean anomaly score by fraud label:')
    print(df.groupby('isFraud')['anomaly_score'].mean())

    #save the model
    Path('src/models').mkdir(parents=True,exist_ok=True)
    joblib.dump(model,'src/models/isolation_forest.joblib')
    print("\n Saved model ro src/models/isolation_forest.joblib")

    df.to_csv("data/processed/paysim_with_anomaly_score.csv", index=False)
    print("Saved feature set with anomaly_score to data/processed/paysim_with_anomaly_score.csv")



