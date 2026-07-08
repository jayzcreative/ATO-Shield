import pandas as pd
import numpy as np

def engineer_paysim_features(df:pd.DataFrame,include_balance_leakage:bool=True)-> pd.DataFrame:
    """
    Transform raw PaySm\im data into model_ready features.

    Args:
    df:raw Paysim dataframe
    include_balance_leakage: If True ,include oldbalance/newbalance raw columns 
                             (use False for the ablation study / leakage-free model)
    """

    data=df.copy()

    #Time feature :Paysim's 'step'=1 hour,744 steps =30 days simulated

    data['hour_of_day']=data['step']%24

    #One hot encode transaction type for categorical feature
    type_dummies=pd.get_dummies(data['type'],prefix='type')
    data=pd.concat([data,type_dummies],axis=1)


    #Engineered balance delte features(legitimate signal ,not raw leakage) 

    data['origin_balance_delta']=data['oldbalanceOrg']-data['newbalanceOrig']
    data['dest_balance_delta']=data['newbalanceDest']-data['oldbalanceDest']

    #flag :does the balance delta NOT match the transaction amount? (mismatch=suspicious)
    data['orig_balance_mismatch']=(
        abs(data['origin_balance_delta']-data['amount']>0.01)
        ).astype(int)


    #Log transform amount (handles skew ,common for financial amounts )
    data['log_amount']=np.log1p(data['amount'])


    #Flag :origin acc emptied completely (common ATO pattern)

    data['orig_emptied']=(data['newbalanceOrig']==0).astype(int)

    # Base feature set (always included)

    feature_cols=[
        'amount','log_amount','hour_of_day','origin_balance_delta',
        'dest_balance_delta','orig_balance_mismatch','orig_emptied',
    ]+ list(type_dummies.columns)


    #Optionally include raw balance columns 

    if include_balance_leakage:
        feature_cols+=['oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']

    #Keep label and g=flagged fraud column separately 
    result=data[feature_cols + ['isFraud','isFlaggedFraud']].copy()
    return result

if __name__ =='__main__':
    #Quick test run
    raw=pd.read_csv('data/raw/PaySim.csv')

    with_leakage = engineer_paysim_features(raw, include_balance_leakage=True)
    without_leakage = engineer_paysim_features(raw, include_balance_leakage=False)

    print("With leakage columns:", with_leakage.shape)
    print("Without leakage columns:", without_leakage.shape)
    print("\nSample (without leakage):")
    print(without_leakage.head())

    with_leakage.to_csv("data/processed/paysim_with_leakage.csv", index=False)
    without_leakage.to_csv("data/processed/paysim_no_leakage.csv", index=False)
    print("\nSaved both versions to data/processed/")