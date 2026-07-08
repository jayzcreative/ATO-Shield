import numpy as np
import pandas as pd

# Load the data
paysim_data=pd.read_csv("data/raw/PaySim.csv")

#printing the shape of the data and columns

print("Shape of the data:", paysim_data.shape)
print("Columns in the data:", paysim_data.columns.tolist())


#Missing values in the data
missing_values=paysim_data.isnull().sum()
print("Missing values in each column:")
print(missing_values)

#Fraud class balance

fraud_class_balance=paysim_data['isFraud'].value_counts(normalize=True)
print(f"Fraud class balance:\n{fraud_class_balance *100}")

#Transaction type distribution

transaction_type_distrubution=paysim_data['type'].value_counts()
print(f"Transaction type distribution:\n{transaction_type_distrubution}")

#Fraud rate by transaction type

fraud_rate_by_transaction_type=paysim_data.groupby('type')['isFraud'].mean()
print(f"Fraud rate by transaction type:\n{fraud_rate_by_transaction_type *100}")
