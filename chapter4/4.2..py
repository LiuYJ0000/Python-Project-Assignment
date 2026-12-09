import pandas as pd

df = pd.read_csv("data.csv")

print(df.head())
print(df.isnull().sum())# Check missing values
df["age"] = df["age"].fillna(20)# Handle missing values(fill)
print(df.head())
