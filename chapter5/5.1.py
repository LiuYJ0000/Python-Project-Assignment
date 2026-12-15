import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
 
housing = fetch_california_housing(as_frame=True)
df = housing.frame
df.head()

# print(df.head(1))
print(df.shape) #check numbers of row and column
print(df.isnull().sum()) #check missing value
stat = df.describe() #basic statistics
stat.to_csv(
    "housing_stats.csv",     
    index=True,            
    encoding="utf-8-sig"
)

#split
#train+validation and test(assigned to test)
x =  df.drop(columns = ["MedHouseVal"]) #others
y =  df["MedHouseVal"] #subject
x_temp,x_test,y_temp,y_test = train_test_split(
    x , y,
    test_size = 0.15,
    random_state = 42
)
#train and validation
x_train,x_val,y_train,y_val = train_test_split(
    x_temp , y_temp,
    test_size = 0.1765, #validation.size = 17.65% * 85% ≈ 15%
    random_state = 42
)

#study and metrics
model = LinearRegression()
pred = model.fit(x_train,y_train)

coef_df = pd.DataFrame({
    "feature" : x_train.columns,
    "coefficient" : model.coef_
})
#                 *intercept*
# intercept_row = pd.DataFrame({
#     "feature" : [x_train.columns],
#     "coefficient" : [model.intercept_]
# })
# coef_df = pd.concat([coef_df,intercept_row],ignore_index=True)

coef_df.to_csv(
    "coefficient.csv",     
    index=True,            
    encoding="utf-8-sig"
)

val_pred = pred.predict(x_val)
test_pred = pred.predict(x_test)

MAE_validation = round(mean_absolute_error(y_val,val_pred),4)
RMSE_validation = round(np.sqrt(mean_squared_error(y_val,val_pred)),4)
R2_validation = round(r2_score(y_val,val_pred),4)

MAE_test = round(mean_absolute_error(y_test,test_pred),4)
RMSE_test = round(np.sqrt(mean_squared_error(y_test,test_pred)),4)
R2_test = round(r2_score(y_test,test_pred),4)

val_metrics = [
    MAE_validation,
    RMSE_validation,
    R2_validation
]
test_metrics = [
    MAE_test,
    RMSE_test,
    R2_test
]
conclusion = pd.DataFrame(
    [val_metrics,test_metrics],
    index = ["Validation","Test"],
    columns = ["MAE","RMSE","R2"]
)
conclusion.to_csv(
    "conclusion_val_test.csv",     
    index=True,            
    encoding="utf-8-sig"
)

# print(MAE_validation)
# print(RMSE_validation)
# print(R2_validation)

#learning curves
sizes = [0.1 , 0.3 , 0.5 , 0.7 , 0.9 , 1.0]
train_err , val_err = [],[] #list used for plot

for s in sizes:
    n = int(len(x_train) * s)
    m = model.fit(x_train[:n],y_train[:n])
    train_err.append(np.sqrt(mean_squared_error(y_train[:n],m.predict(x_train[:n]))))    
    val_err.append(np.sqrt(mean_squared_error(y_val,m.predict(x_val))))

plt.plot(
    sizes,
    train_err,
    label = "Train",
    c = "tab:red"
    )
plt.plot(
    sizes,
    val_err,
    label = "Validation",
    c = "tab:blue"
    )
plt.xlabel("Train data ratio")
plt.ylabel("RMSE")
plt.legend()
plt.show()



