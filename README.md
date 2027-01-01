# Python Project Assignment

## Requirements
Python 3.9+

## Setup
python -m venv .venv
python -m pip install -r requirements.txt

## Run
python chapter4/4.1.py
python chapter4/4.4.py
python chapter4/4.5.py
python chapter5/5.1.py
python chapter6/6.1.py

## Data and outputs
chapter4/tables/data.csv: Sample Input Data
chapter4/tables/iris_stats.csv:Basic Statistics of Iris Data
chapter4/images/:Visualization of Sample Input Data
chapter4/images/:Visualization of Iris Data
chapter5/tables/: Regression Results
chapter6/tables/:Accuracy


## Reproducibility
random_state=42; split=70/15/15

Train (70%): Fits the model and computes scaling parameters (such as StandardScaler mean and standard deviation).

Validation (15%): Compares models or preprocessing choices and checks for overfitting.

Test (15%): Evaluated once at the very end for an unbiased final score; never used for tuning or model selection.

## Known limitations
Downloading the California Housing data may require an internet connection.