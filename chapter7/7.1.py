import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

wine = load_wine(as_frame=True)
x = wine.data
y = wine.target
# print(x.shape)
print(y.value_counts().sort_index())
print(x.isna().sum().sum())
print(wine.feature_names)
print(wine.target_names)

x_temp, x_test, y_temp, y_test = train_test_split( # test data size
    x, y, 
    test_size=0.15, 
    stratify=y,   # keep target rate
    random_state=42)
x_train, x_val, y_train, y_val = train_test_split( # train and validation data size
    x_temp, y_temp, 
    test_size=0.1765,
    stratify=y_temp, 
    random_state=42)

# training
Logistic = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000 , random_state=42))
# logistic = Logistic.fit(x_train, y_train)
Logistic.fit(x_train, y_train)

Tree  = DecisionTreeClassifier(max_depth=4, random_state=42)
Tree.fit(x_train, y_train)
 
Forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
Forest.fit(x_train, y_train)

models = {
    "Logistic Regression" : Logistic,
    "Decision Tree" : Tree,
    "Random Forest" : Forest
    }
rows = []
cms = {}
labels=[0, 1, 2]
for name,model in models.items():
    pred = model.predict(x_val)
    cm = confusion_matrix(y_val, pred, labels=labels)
    cms[name] = cm
    rows.append({"Model" : name,
                "Validation Accuracy" : accuracy_score(y_val,pred),
                "Precision": precision_score(y_val, pred, average='macro', zero_division=0),
                "Recall": recall_score(y_val, pred, average='macro', zero_division=0),
                "F1": f1_score(y_val, pred, average='macro', zero_division=0)}
                )
    print(f"=== {name} confusion_matrix===")
    print(cm, "\n")

compare_df = pd.DataFrame(rows)
compare_df.to_csv(
    Path(__file__).resolve().parent / "tables" / "4 metrics.csv",
    index=True,
    encoding="utf-8-sig"
)

# Rank
simplicity_rank = {
    "Logistic Regression": 0,  
    "Decision Tree": 1,         
    "Random Forest": 2,         
}
compare_df["simplicity_rank"] = compare_df["Model"].map(simplicity_rank)

best_row = compare_df.sort_values(
    by=["F1", "simplicity_rank", "Validation Accuracy"],
    ascending=[False, True, False],
).iloc[0]

# test(simplist)
best_value = compare_df.loc[compare_df["F1"].idxmax()]
best_name = best_value["Model"]
best_model = models[best_name]
print("best model:",best_name)

test_pred = best_model.predict(x_test)
test_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)
test_cm = confusion_matrix(y_test, test_pred, labels=labels)
print("test F1:",test_f1)
print("test comfusion matrix:\n",test_cm)


