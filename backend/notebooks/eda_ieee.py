import pandas as pd

train_transactions = pd.read_csv("data/raw/train_transaction.csv")
train_identity = pd.read_csv("data/raw/train_identity.csv")

print("Shape of train_transaction data:", train_transactions.shape)
print("Shape of train_identity data:", train_identity.shape)

#Merge on 'TransactionID'-left  join since not every transaction has an identity data
ieee_data=train_transactions.merge(train_identity,on='TransactionID',how='left')

print("\n Merged shape:",ieee_data.shape)

#Fraud class balance
fraud_class_balance=ieee_data['isFraud'].value_counts(normalize=True)
print(f"Fraud class balance:\n{fraud_class_balance *100}")

#Missing values -top 20 worst columns
missing_pct=(ieee_data.isnull().sum()/len(ieee_data)*100).sort_values(ascending=False)
print("\nTop 20 columns withmissing values:")
print(missing_pct.head(20))

#How many columns are unsably sparse (>90% missing))

very_sparse=missing_pct[missing_pct>90]
print(f"\nNumber of very sparse columns (>90% missing): {len(very_sparse)}")

#How many ros actually have identity data at all?

has_identity=ieee_data['DeviceType'].notnull().sum() if 'DeviceType' in ieee_data.columns else  "column not found"
print(f"\n Rows with identity data (Devicetype present): {has_identity} out of {len(ieee_data)}"    )

#save the merged data to a new CSV file
ieee_data.to_csv("data/processed/ieee_merged.csv",index=False)
print("\n Merged data saved to data/processed/ieee_merged.csv")