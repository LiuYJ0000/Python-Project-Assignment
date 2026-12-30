from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).resolve().parent/"tables"/"data.csv"
df = pd.read_csv(DATA_PATH)
OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)

def scatter(df):
    fig, ax = plt.subplots(figsize=(6, 4)) 
    ax.scatter(df["age"],df["score"])
    ax.set(
        xlabel = "age",
        ylabel = "score",
        title = "scatter plot"
    )
    fig.tight_layout()
    fig.savefig(OUT / "data_scatter.png", dpi=150)
    plt.close(fig)
scatter(df)

def histogram(df):
    fig, ax = plt.subplots(figsize=(6, 4)) 
    ax.hist(df["score"],bins=10)
    ax.set(
        xlabel = "score",
        ylabel = "frequency",
        title = "histogram"
    )
    fig.tight_layout()
    fig.savefig(OUT / "data_histogram.png", dpi=150)
    plt.close(fig)
histogram(df)

def line(df):
    fig, ax = plt.subplots(figsize=(6, 4)) 
    ax.plot(df["age"],df["score"])
    ax.set(
        xlabel = "age",
        ylabel = "score",
        title = "line graph"
    )
    fig.tight_layout()
    fig.savefig(OUT / "data_line.png", dpi=150)
    plt.close(fig)
line(df)