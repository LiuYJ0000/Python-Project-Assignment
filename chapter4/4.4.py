import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data.csv")

plt.scatter(df["age"],df["score"])
plt.xlabel("age")
plt.ylabel("score")
plt.title("scatter plot")
plt.show()

plt.hist(df["score"],bins=10)
plt.xlabel("score")
plt.ylabel("frequency")
plt.title("histogram")
plt.show()

plt.plot(df["age"],df["score"])
plt.xlabel("age")
plt.ylabel("score")
plt.title("line graph")
plt.show()