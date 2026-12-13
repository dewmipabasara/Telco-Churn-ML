  
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
BASE = Path(__file__).parent
DATA = BASE / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = BASE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
COLORS = {"No": "#4C72B0", "Yes": "#C44E52"}
results = {}


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 1. LOAD AND INSPECT
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA)
results["shape_raw"] = list(df.shape)
results["duplicates"] = int(df.duplicated().sum())
results["duplicate_ids"] = int(df["customerID"].duplicated().sum())

# TotalCharges is stored as text because 11 rows contain a blank string
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan), errors="coerce")
results["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
blank_rows = df[df["TotalCharges"].isna()]
results["blank_totalcharges_tenure"] = blank_rows["tenure"].unique().tolist()
# These customers have tenure 0 (never billed) so TotalCharges is genuinely 0
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

results["churn_counts"] = df["Churn"].value_counts().to_dict()
results["churn_rate"] = float((df["Churn"] == "Yes").mean())

# ----------------------------------------------------------------------------
# 2. CLEANING AND FEATURE ENGINEERING
# ----------------------------------------------------------------------------
df = df.drop(columns=["customerID"])  # identifier, no predictive value
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

# "No internet service" / "No phone service" duplicate information already held in
# InternetService / PhoneService, so they are merged into "No".
service_cols = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
for c in service_cols:
    df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})

# Engineered features
df["NumAddOns"] = (df[["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                       "StreamingTV", "StreamingMovies"]] == "Yes").sum(axis=1)
df["AvgMonthlySpend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].replace(0, 1),
                                 df["MonthlyCharges"])

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "NumAddOns", "AvgMonthlySpend"]
categorical_features = [c for c in X.columns if c not in numeric_features]

