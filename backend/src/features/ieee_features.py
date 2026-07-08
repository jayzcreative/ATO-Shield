import pandas as pd
import numpy as np

def engineer_ieee_features(df:pd.DataFrame,missing_threshold:float=90.0) -> pd.DataFrame:

    """
    Transforms merged IEEE-CIS (train_transaction + train_identity) into model-ready features.

    Args:
        df: merged IEEE-CIS dataframe (output of the train_transaction/train_identity merge)
        missing_threshold: drop columns with missing % above this value
    
    """
    data=df.copy()

    #----Drop columns that are too sparse to be useful___
    missing_pct=data.isnull().sum()/len(data)*100
    cols_to_drop=missing_pct[missing_pct>missing_threshold].index.tolist()
    data=data.drop(columns=cols_to_drop)
    print(f"Dropped {len(cols_to_drop)} columns with > {missing_threshold}% missing")

    #-----Time feature fr from TransactionID 

    data['hour_of_day']=(data['TransactionDT']/3600) %24
    data['day_of_week']=(data['TransactionDT']/(3600 *24))%7

    #-----Missingness as signal

    if 'DeviceType' in data.columns:
        data['has_identity']=data['DeviceType'].notnull().astype(int)
    else:
        data['has_identity']=0

    #---Log transform amount

    data['log_amount']=np.log1p(data['TransactionAmt'])

    #---One hot encode key categoricals

    categorical_cols=[c for c in ['ProductCD','card4','card6','DeviceType'] if c in data.columns]

    for col in categorical_cols:
        dummies=pd.get_dummies(data[col],prefix=col)
        data=pd.concat([data,dummies],axis=1)

    #---Fill remaining missing numerical values with sentinel value

    numeric_cols=data.select_dtypes(include=[np.number]).columns
    data[numeric_cols]=data[numeric_cols].fillna(-999)

    #----Drop pure identifier 
    drop_cols=['TransactionID','TransactionDT','TransactionAmt']+categorical_cols
    drop_cols=[c for c in drop_cols if c in data.columns]
    data=data.drop(columns=drop_cols)

    return data

if __name__ == "__main__":
    merged = pd.read_csv("data/processed/ieee_merged.csv")

    engineered = engineer_ieee_features(merged)

    print("\nFinal shape:", engineered.shape)
    print("\nSample:")
    print(engineered.head())

    engineered.to_csv("data/processed/ieee_engineered.csv", index=False)
    print("\nSaved to data/processed/ieee_engineered.csv")
