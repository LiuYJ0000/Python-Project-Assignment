import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

print(df.head())
print(df.isnull().sum())

#basic statistics
stat =  df.groupby("species").agg(["max","min","std","median","mean"]).round(2)
stat.to_csv(
    "iris_stats.csv",     
    index=True,            
    encoding="utf-8-sig"
)
#print("basic statistics: ",stat)
#markdown
#md_table = stat.to_markdown()
#md_filename = "iris_stats.md"

#with open(md_filename, "w", encoding="utf-8") as f:
#    f.write(md_table)

species_styles = {
    "setosa" : ("tab:red"),
    "versicolor" : ("tab:orange"),
    "virginica" : ("tab:blue")
}

#scatter plot
for sp,color in species_styles.items():
    sub = df[df["species"] == sp] #current subject
    plt.scatter(
       sub["sepal length (cm)"],
       sub["petal length (cm)"],
       c = color,
       label = sp
    )
plt.xlabel("sepal length (cm)")
plt.ylabel("petal length (cm)")
plt.title("scatter plot of sepal length vs. petal length")
plt.legend(title="Species")
plt.show()
    
#histogram
for sp,color in species_styles.items():
    petal_len = df.loc[df["species"] == sp , "petal length (cm)"]
    plt.hist(
        petal_len,
        bins = 15,
        color = color,
        alpha = 0.6,
        label = sp,
        edgecolor = "black",
        linewidth = 0.5
    )
plt.xlabel("petal length (cm)")
plt.ylabel("frequency")
plt.title("distribution of petal length")
plt.legend(title="Species")
plt.show()
