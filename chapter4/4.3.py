from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent/"tables"/"data.csv"
df = pd.read_csv(DATA_PATH)

summary = df.groupby("sex")["score"].mean()
print(summary)