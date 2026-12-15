 

markdown
# Telco Customer Churn Prediction

CM2604 Machine Learning, Coursework Part 01 (2026/2027)
Author: R.T.D. Pabasara [2522837]

## Overview
This project predicts whether a telecom customer will churn (cancel their service). It uses the IBM Telco Customer Churn dataset (7,043 customers, 20 attributes) and compares three models: K-Nearest Neighbours, Logistic Regression and Random Forest. Each is evaluated with default hyperparameters and with hyperparameters tuned by grid search.

## Project structure

.
├── churn_analysis.py     # full pipeline: EDA, preprocessing, models, tuning, evaluation
├── requirements.txt      # Python dependencies
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── outputs/              # generated when the script runs
    ├── figures/          # EDA and evaluation plots
    ├── model_comparison.csv
    └── results.json


## Dataset
Telco Customer Churn (IBM sample data), available on Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Place the CSV in the `data/` folder with the file name shown above.

## Setup
Requires Python 3.10 or newer.


pip install -r requirements.txt


## How to run

2522837.py

The script takes about 3-5 minutes because of the grid search. It prints the model comparison table, saves all figures and results to `outputs/`, and runs the subgroup fairness check.

## What the script does
1. Loads and inspects the data (missing values, duplicates, class balance)
2. Cleans the data and engineers two features (NumAddOns, AvgMonthlySpend)
3. Performs exploratory data analysis and saves plots
4. Makes a stratified 80/20 train/test split before any fitting
5. Builds preprocessing pipelines (imputation, scaling, one-hot encoding)
6. Trains KNN, Logistic Regression and Random Forest with default and tuned settings (5-fold GridSearchCV, F1 scoring)
7. Evaluates the models on the test set and saves confusion matrices, ROC curves and feature importances
8. Audits the best model for fairness across gender and senior-citizen groups

## Results (test set, tuned models)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0.774 | 0.577 | 0.559 | 0.568 | 0.828 |
| Logistic Regression | 0.743 | 0.510 | 0.781 | 0.617 | 0.837 |
| Random Forest | 0.764 | 0.537 | 0.799 | 0.642 | 0.845 |

The tuned Random Forest performed best on F1, recall and ROC-AUC.

## Reproducibility
A fixed random seed (42) is used throughout. Results were produced with scikit-learn 1.9.1. Other versions may behave differently or give slightly different numbers.


 