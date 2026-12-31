import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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
logistic = Logistic.fit(x_train, y_train)

Tree  = DecisionTreeClassifier(max_depth=4, random_state=42)
Tree.fit(x_train, y_train)
# print("tree depth:", Tree.get_depth,
#       "tree leaves:", Tree.get_n_leaves)


Forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
Forest.fit(x_train, y_train)
# print("forest predict:",Forest.predict(x_val[:5]))

# assignment
# def accuracy(tree_depth,forest_esti):
Tree  = DecisionTreeClassifier(max_depth=4, random_state=42)
Tree.fit(x_train, y_train)
# print("tree depth:", Tree.get_depth,
#       "tree leaves:", Tree.get_n_leaves)
Forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
Forest.fit(x_train, y_train)
# print("forest predict:",Forest.predict(x_val[:5]))
models = {
    "Logistic Regression" : logistic,
    "Decision Tree" : Tree,
    "Random Forest" : Forest
    }
rows = []
for name,model in models.items():
    pred = model.predict(x_val)
    rows.append({"Model" : name,
                 "Validation Accuracy" : accuracy_score(y_val,pred)})
#    return rows

# result   
results_df = pd.DataFrame(rows)
results_df.to_csv(
    Path(__file__).resolve().parent / "tables" / "Validation Accuracy.csv",
    index=True,
    encoding="utf-8-sig"
)

# compare
tree_rows = []
for d in [2, 4, 6]:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(x_train, y_train)
    tree_rows.append({
        "max_depth": d,
        "val_accracy": accuracy_score(y_val, tree.predict(x_val)),
    })
pd.DataFrame(tree_rows).to_csv(
    Path(__file__).resolve().parent / "tables" / "Compare_Tree.csv",
    index=False,
    encoding="utf-8-sig"
)

forest_rows = []
for n in [50, 100, 200]:
    forest = RandomForestClassifier(n_estimators=n, max_depth=5, random_state=42)
    forest.fit(x_train, y_train)
    forest_rows.append({
        "n_estimators": n,
        "val_accuracy": accuracy_score(y_val, forest.predict(x_val)),
    })
pd.DataFrame(forest_rows).to_csv(
    Path(__file__).resolve().parent / "tables" / "Compare_Forest.csv",
    index=False,
    encoding="utf-8-sig"
)

best_row = results_df.loc[results_df["Validation Accuracy"].idxmax()]
best_name = best_row["Model"]
best_model = models[best_name]
print("Test Accuracy:",accuracy_score(y_test, best_model.predict(x_test)))