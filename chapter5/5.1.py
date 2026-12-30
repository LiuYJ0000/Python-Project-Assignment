from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.base import clone
 
housing = fetch_california_housing(as_frame=True)
df = housing.frame
df.head()

# print(df.head(1))
print(df.shape) #check numbers of row and column
print(df.isnull().sum()) #check missing value
stat = df.describe() #basic statistics
# stat.to_csv(
#     Path(__file__).resolve().parent / "tables" / "housing_stats.csv",  
#     index=True,            
#     encoding="utf-8-sig"
# )

#split
#train+validation and test(assigned to test)
x =  df.drop(columns = ["MedHouseVal"]) #others
y =  df["MedHouseVal"] #subject
x_temp,x_test,y_temp,y_test = train_test_split(
    x , y,
    test_size = 0.15,
    random_state = 42
)
# train and validation
x_train,x_val,y_train,y_val = train_test_split(
    x_temp , y_temp,
    test_size = 0.1765, # validation.size = 17.65% * 85% ≈ 15%
    random_state = 42
)

# study and metrics
# model = LinearRegression()
# model.fit(x_train,y_train)

 # step①:fit using 'train'
pipeline = make_pipeline(StandardScaler(), LinearRegression())
pipeline.fit(x_train, y_train)



# standardization coefficient
scaled_coef = pipeline.named_steps["linearregression"].coef_
# for feature, coefficient in zip(x_train.columns, scaled_coef):
#     print(feature, round(coefficient, 4))
coef_df = pd.DataFrame({
    "feature" : x_train.columns,
    "coefficient" : np.round(scaled_coef,4)
})
#                 *intercept*
# intercept_row = pd.DataFrame({
#     "feature" : [x_train.columns],
#     "coefficient" : [model.intercept_]
# })
# coef_df = pd.concat([coef_df,intercept_row],ignore_index=True)

coef_df.to_csv(
    Path(__file__).resolve().parent / "tables" / "coefficient(preprocessed).csv",     
    index=False,            
    encoding="utf-8-sig"
)
train_pred = pipeline.predict(x_train)
val_pred = pipeline.predict(x_val)

def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }

print(regression_metrics(y_val, val_pred))
print(regression_metrics(y_train, train_pred))


# step②:using validation to compare
# Minimum assessment process
candidates = {
    "linear": clone(pipeline),
}
validation_scores = {}
for name, candidate in candidates.items():
    candidate.fit(x_train, y_train)
    validation_scores[name] = regression_metrics(
        y_val, candidate.predict(x_val))

best_name = min(validation_scores,
                 key=lambda k: validation_scores[k]["RMSE"])# lambda k:order
final_model = candidates[best_name]



# learning curves
OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)

fractions = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
train_rmse, val_rmse = [], []

for fraction in fractions:
    n = max(2, int(len(x_train) * fraction)) # avoid fitting degradation
    subset = x_train.sample(n=n, random_state=42)
    target_subset = y_train.loc[subset.index] 
    fitted = clone(pipeline).fit(subset, target_subset) # keep consistance
    train_rmse.append(regression_metrics(
        target_subset, fitted.predict(subset))["RMSE"])
    val_rmse.append(regression_metrics(
        y_val, fitted.predict(x_val))["RMSE"])

def learning_curves(fractions,train_rmse,val_rmse):
    fig, ax = plt.subplots(figsize=(6, 4)) 
    ax.plot(
        fractions,
        train_rmse,
        label = "Train",
        c = "tab:red"
    )
    ax.plot(
        fractions,
        val_rmse,
        label = "Validation",
        c = "tab:blue"
    )
    ax.set(
        xlabel = "Train data ratio",
        ylabel = "RMSE"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "learning curves.png", dpi=150)
    plt.close(fig)
learning_curves(fractions,train_rmse,val_rmse)

# After determining the model, use 'test'
final_test = regression_metrics(y_test, final_model.predict(x_test))
print(best_name, final_test)
conclusion = pd.DataFrame(
    [regression_metrics(y_val, val_pred),final_test],
    index = ["Validation","Test"],
    columns = ["MAE","RMSE","R2"]
)
conclusion.to_csv(
    Path(__file__).resolve().parent / "tables" / "conclusion_val_test.csv",      
    index=False,            
    encoding="utf-8-sig"
)

