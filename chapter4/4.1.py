from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent/"tables"/"data.csv"
df = pd.read_csv(DATA_PATH)

print(df.head())
print(df.describe())