import numpy as np

arr = np.arange(100).reshape(10,10)

row_means = arr.mean(axis = 1)
column_means = arr.mean(axis = 0)

print("row:",row_means)
print("column:",column_means)