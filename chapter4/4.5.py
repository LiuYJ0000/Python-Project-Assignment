from pathlib import Path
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
    Path(__file__).resolve().parent / "tables" / "iris_stats.csv",     
    index=True,            
    encoding="utf-8-sig"
)
#print("basic statistics: ",stat)
#markdown
#md_table = stat.to_markdown()
#md_filename = "iris_stats.md"

#with open(md_filename, "w", encoding="utf-8") as f:
#    f.write(md_table)

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)

species_styles = {
    "setosa" : "tab:red",
    "versicolor" : "tab:orange",
    "virginica" : "tab:blue"
}

#scatter plot
def plot_iris_scatter(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    # for species, group in df.groupby("species"):
        # ax.scatter(group["sepal length (cm)"],
        #        group["petal length (cm)"],
        #        label=species, alpha=0.7)
    # keep consistent with the report 
    for sp,color in species_styles.items():
        sub = df[df["species"] == sp]
        ax.scatter(
        sub["sepal length (cm)"],
        sub["petal length (cm)"],
        label=sp, c = color)
    ax.set(xlabel="sepal length (cm)", 
           ylabel="petal length (cm)",
           title = "scatter plot of sepal length vs. petal length")
    ax.legend(title="Species")
    fig.tight_layout()
    fig.savefig(OUT / "iris_scatter.png", dpi=150)
    plt.close(fig)

plot_iris_scatter(df)

#histogram
def plot_iris_histogram(df):
    fig, ax = plt.subplots(figsize=(6, 4)) 
    # for species, group in df.groupby("species"):
        # ax.hist(group["petal length (cm)"],
        #        label=species, alpha=0.6, bins = 15, edgecolor = "black")
    # keep consistent with the report 
    for sp,color in species_styles.items():
        petal_len = df.loc[df["species"] == sp , "petal length (cm)"]
        ax.hist(petal_len, 
                bins = 15, 
                color = color, 
                alpha = 0.6,
                label = sp,
                edgecolor = "black",
                linewidth = 0.5
                )
    ax.set(xlabel="petal length (cm)", 
           ylabel="frequency",
           title = "distribution of petal length")
    ax.legend(title="Species")
    fig.tight_layout()
    fig.savefig(OUT / "iris_petal_hist.png", dpi=150)
    plt.close(fig)

plot_iris_histogram(df)
