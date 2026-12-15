  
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

# ----------------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------------------------------
eda = df.copy()

# 3.1 class distribution
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
counts = eda["Churn"].value_counts()
ax[0].bar(counts.index, counts.values, color=[COLORS[i] for i in counts.index])
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 60, f"{v}\n({v / len(eda):.1%})", ha="center")
ax[0].set_ylim(0, counts.max() * 1.2)
ax[0].set_title("Churn class distribution")
ax[0].set_ylabel("Customers")
ax[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
          colors=[COLORS[i] for i in counts.index], startangle=90)
ax[1].set_title("Churn proportion")
savefig("01_class_distribution.png")

# 3.2 numeric distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=eda, x=col, hue="Churn", kde=True, stat="density", common_norm=False,
                 palette=COLORS, ax=ax, bins=30)
    ax.set_title(f"{col} by churn")
savefig("02_numeric_distributions.png")

# 3.3 boxplots (outlier check)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.boxplot(data=eda, x="Churn", y=col, palette=COLORS, ax=ax)
    ax.set_title(f"{col} by churn")
savefig("03_boxplots.png")

# 3.4 churn rate for key categorical features
cat_plot = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
churn_rates = {}
for ax, col in zip(axes.ravel(), cat_plot):
    rate = eda.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False)
    churn_rates[col] = {k: round(float(v), 4) for k, v in rate.items()}
    sns.barplot(x=rate.values * 100, y=rate.index, color="#C44E52", ax=ax)
    ax.axvline(results["churn_rate"] * 100, color="black", ls="--", lw=1)
    ax.set_xlabel("Churn rate (%)")
    ax.set_ylabel("")
    ax.set_title(col)
    for i, v in enumerate(rate.values * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(rate.values * 100) * 1.2)
savefig("04_churn_rate_by_category.png")
results["churn_rates_by_category"] = churn_rates

# 3.5 churn rate by tenure band
eda["TenureBand"] = pd.cut(eda["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
band = eda.groupby("TenureBand", observed=True)["Churn"].apply(lambda s: (s == "Yes").mean())
results["churn_by_tenure_band"] = {str(k): round(float(v), 4) for k, v in band.items()}
plt.figure(figsize=(6, 4))
sns.barplot(x=band.index.astype(str), y=band.values * 100, color="#C44E52")
plt.xlabel("Tenure (months)")
plt.ylabel("Churn rate (%)")
plt.title("Churn rate by tenure band")
for i, v in enumerate(band.values * 100):
    plt.text(i, v + 0.7, f"{v:.1f}%", ha="center")
savefig("05_churn_by_tenure_band.png")

# 3.6 correlation heatmap (numeric + target)
corr_df = eda[numeric_features].copy()
corr_df["Churn"] = y.values
corr = corr_df.corr()
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True)
plt.title("Correlation matrix (numeric features and churn)")
savefig("06_correlation_heatmap.png")
results["corr_with_churn"] = {k: round(float(v), 3) for k, v in corr["Churn"].items()}
results["corr_tenure_totalcharges"] = round(float(corr.loc["tenure", "TotalCharges"]), 3)
results["corr_monthly_totalcharges"] = round(float(corr.loc["MonthlyCharges", "TotalCharges"]), 3)

# 3.7 Contract x InternetService
ct = eda.groupby(["Contract", "InternetService"])["Churn"].apply(lambda s: (s == "Yes").mean()).unstack()
results["churn_contract_internet"] = {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in ct.to_dict("index").items()}
plt.figure(figsize=(6.5, 4))
sns.heatmap(ct * 100, annot=True, fmt=".1f", cmap="Reds")
plt.title("Churn rate (%) by contract and internet service")
savefig("07_contract_internet_heatmap.png")

results["summary_stats"] = eda[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_dict()
results["mean_by_churn"] = eda.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2).to_dict("index")
results["median_by_churn"] = eda.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].median().round(2).to_dict("index")

# ----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT (before any fitting to avoid data leakage)
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
results["split"] = {"train": int(len(X_train)), "test": int(len(X_test)),
                    "train_churn_rate": round(float(y_train.mean()), 4),
                    "test_churn_rate": round(float(y_test.mean()), 4)}

# ----------------------------------------------------------------------------
# 5. PREPROCESSING PIPELINE (fitted on training folds only)
# ----------------------------------------------------------------------------
def make_preprocessor(scale=True):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_features),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical_features),
    ])


models = {
    "KNN": (Pipeline([("prep", make_preprocessor(True)), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41],
             "clf__weights": ["uniform", "distance"],
             "clf__metric": ["euclidean", "manhattan"]}),
    "Logistic Regression": (Pipeline([("prep", make_preprocessor(True)),
                                      ("clf", LogisticRegression(solver="liblinear", max_iter=2000,
                                                                 random_state=SEED))]),
                            {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                             "clf__penalty": ["l1", "l2"],
                             "clf__class_weight": [None, "balanced"]}),
    "Random Forest": (Pipeline([("prep", make_preprocessor(False)),
                                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
                      {"clf__n_estimators": [100, 300],
                       "clf__max_depth": [5, 8, 12, None],
                       "clf__min_samples_leaf": [1, 5, 10],
                       "clf__class_weight": [None, "balanced"]}),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate(model, name, setting):
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"Model": name, "Setting": setting,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}, proba


# ----------------------------------------------------------------------------
# 6. EXPERIMENT A: default hyperparameters  |  EXPERIMENT B: tuned (GridSearchCV)
# ----------------------------------------------------------------------------
rows, probas, fitted_tuned, best_params, cv_scores = [], {}, {}, {}, {}
for name, (pipe, grid) in models.items():
    # Setting A - defaults
    base = pipe.fit(X_train, y_train)
    cv_f1_default = cross_val_score(pipe, X_train, y_train, scoring="f1", cv=cv).mean()
    r, p = evaluate(base, name, "Default")
    r["CV F1 (train)"] = cv_f1_default
    rows.append(r)
    probas[(name, "Default")] = p

    # Setting B - tuned
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    cv_scores[name] = {"best_cv_f1": round(float(gs.best_score_), 4), "n_candidates": len(gs.cv_results_["params"])}
    fitted_tuned[name] = gs.best_estimator_
    r, p = evaluate(gs.best_estimator_, name, "Tuned")
    r["CV F1 (train)"] = gs.best_score_
    rows.append(r)
    probas[(name, "Tuned")] = p
    print(f"{name}: best params {best_params[name]}  CV F1 {gs.best_score_:.4f}")
    
res = pd.DataFrame(rows)
res.to_csv(OUT / "model_comparison.csv", index=False)
results["model_comparison"] = res.round(4).to_dict("records")
results["best_params"] = {k: {kk: (None if vv is None else vv) for kk, vv in v.items()} for k, v in best_params.items()}
results["cv_info"] = cv_scores
print(res.round(3).to_string())

# ----------------------------------------------------------------------------
# 7. EVALUATION FIGURES
# ----------------------------------------------------------------------------
# 7.1 Confusion matrices (tuned)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, name in zip(axes, models):
    cm = confusion_matrix(y_test, fitted_tuned[name].predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    ax.set_title(f"{name} (tuned)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
savefig("08_confusion_matrices.png")

# 7.2 ROC curves (tuned) and (default)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, setting in zip(axes, ["Default", "Tuned"]):
    for name in models:
        fpr, tpr, _ = roc_curve(y_test, probas[(name, setting)])
        auc = roc_auc_score(y_test, probas[(name, setting)])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves - {setting} settings")
    ax.legend(loc="lower right")
savefig("09_roc_curves.png")

# 7.3 Metric comparison bar chart
melt = res.melt(id_vars=["Model", "Setting"], value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                var_name="Metric", value_name="Score")
g = sns.catplot(data=melt, x="Metric", y="Score", hue="Model", col="Setting", kind="bar",
                height=4.2, aspect=1.35)
g.set(ylim=(0, 1))
savefig("10_metric_comparison.png")

# 7.4 Feature importance (RF) and coefficients (LR) with readable names
def feature_names(pipeline):
    return pipeline.named_steps["prep"].get_feature_names_out()


def clean(n):
    return n.replace("num__", "").replace("cat__", "")


rf = fitted_tuned["Random Forest"]
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=[clean(n) for n in feature_names(rf)])
imp = imp.sort_values(ascending=False).head(12)
results["rf_top_features"] = {k: round(float(v), 4) for k, v in imp.items()}
lr = fitted_tuned["Logistic Regression"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=[clean(n) for n in feature_names(lr)])
top_coef = coef.reindex(coef.abs().sort_values(ascending=False).head(12).index)
results["lr_top_coefficients"] = {k: round(float(v), 3) for k, v in top_coef.items()}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
imp[::-1].plot.barh(ax=axes[0], color="#4C72B0")
axes[0].set_title("Random Forest - top 12 feature importances")
top_coef[::-1].plot.barh(ax=axes[1], color=["#C44E52" if v > 0 else "#4C72B0" for v in top_coef[::-1]])
axes[1].set_title("Logistic Regression - top 12 coefficients\n(red = raises churn risk)")
savefig("11_feature_importance.png")

# ----------------------------------------------------------------------------
# 8. SUBGROUP (FAIRNESS) CHECK - best model on the test set
# ----------------------------------------------------------------------------
best_name = res[res["Setting"] == "Tuned"].sort_values("F1", ascending=False).iloc[0]["Model"]
best_model = fitted_tuned[best_name]
pred_best = best_model.predict(X_test)
fair = {}
for attr in ["gender", "SeniorCitizen"]:
    fair[attr] = {}
    for grp in sorted(X_test[attr].unique()):
        m = (X_test[attr] == grp).values
        fair[attr][grp] = {"n": int(m.sum()),
                           "actual_churn_rate": round(float(y_test[m].mean()), 3),
                           "selection_rate": round(float(pred_best[m].mean()), 3),
                           "recall": round(float(recall_score(y_test[m], pred_best[m])), 3),
                           "precision": round(float(precision_score(y_test[m], pred_best[m])), 3),
                           "false_positive_rate": round(float(((pred_best[m] == 1) & (y_test[m] == 0)).sum() / (y_test[m] == 0).sum()), 3)}
results["best_model"] = best_name
results["fairness"] = fair
print("Fairness check:", json.dumps(fair, indent=1))

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("Done. Outputs in", OUT)
