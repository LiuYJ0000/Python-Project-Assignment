import pandas as pd

df = pd.read_csv("data.csv")

summary = df.groupby("sex")["score"].mean()
print(summary)