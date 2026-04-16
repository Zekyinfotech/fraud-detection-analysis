"""
fraud_detection_analysis.py
────────────────────────────
Full end-to-end analysis pipeline.
Run this script directly OR open as a notebook via:
    jupytext --to notebook fraud_detection_analysis.py

Sections
--------
0. Setup & Configuration
1. Exploratory Data Analysis (EDA)
2. Data Preprocessing
3. Feature Engineering
4. Class Imbalance Analysis
5. Model Training
6. Model Evaluation (PR-AUC, Cost, Threshold Analysis)
7. SHAP Explainability
8. Drift Monitoring Framework
9. Production Readiness Notes
"""

# %% [markdown]
# # Fraud Detection Analysis
# **Dataset**: IEEE-CIS Fraud Detection (Kaggle)
# **Primary metric**: PR-AUC (not ROC-AUC — see justification in evaluation.py)
# **Author**: Your Name

# %% ── 0. Setup ────────────────────────────────────────────────────── #
import sys
import warnings
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import (
    DataPreprocessor,
    FeatureEngineer,
    FraudDetectionModels,
    ModelEvaluator,
    ModelExplainer,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("colorblind")

CONFIG = "config/config.yaml"
with open(CONFIG) as f:
    cfg = yaml.safe_load(f)

# %% [markdown]
# ## 1. Exploratory Data Analysis

# %% ── 1a. Load raw data ──────────────────────────────────────────── #
preprocessor = DataPreprocessor(CONFIG)
df_raw = preprocessor.load_raw()
print(f"Shape: {df_raw.shape}")
print(f"\nFraud rate: {df_raw['isFraud'].mean():.4%}  "
      f"({df_raw['isFraud'].sum():,} fraudulent transactions)")

# %% ── 1b. Class imbalance ────────────────────────────────────────── #
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Raw counts
counts = df_raw["isFraud"].value_counts()
axes[0].bar(["Legitimate", "Fraud"], counts.values,
            color=["#4C72B0", "#DD8452"], edgecolor="white", linewidth=1.5)
axes[0].set_title("Class Distribution (Raw Counts)", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 1000, f"{v:,}\n({v/len(df_raw):.2%})",
                 ha="center", fontsize=11)

# Log scale
axes[1].bar(["Legitimate", "Fraud"], counts.values,
            color=["#4C72B0", "#DD8452"], edgecolor="white", linewidth=1.5)
axes[1].set_yscale("log")
axes[1].set_title("Class Distribution (Log Scale)", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Count (log)")
plt.suptitle("⚠️  Severe Class Imbalance — 577:1 ratio", fontsize=14,
             fontweight="bold", color="#C44E52")
plt.tight_layout()
plt.savefig("reports/figures/class_imbalance.png", dpi=150)
plt.show()

# %% ── 1c. Transaction amount distribution ───────────────────────── #
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, col, label in zip(
    axes,
    ["TransactionAmt", "TransactionAmt"],
    ["Raw Amount ($)", "Log Amount (log1p)"],
):
    data_legit = df_raw.loc[df_raw["isFraud"] == 0, "TransactionAmt"]
    data_fraud = df_raw.loc[df_raw["isFraud"] == 1, "TransactionAmt"]
    if "Log" in label:
        data_legit = np.log1p(data_legit)
        data_fraud = np.log1p(data_fraud)
    ax.hist(data_legit.clip(upper=np.percentile(data_legit, 99)),
            bins=60, alpha=0.6, label="Legitimate", color="#4C72B0", density=True)
    ax.hist(data_fraud.clip(upper=np.percentile(data_fraud, 99)),
            bins=60, alpha=0.7, label="Fraud", color="#DD8452", density=True)
    ax.set_xlabel(label, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.legend(fontsize=11)

plt.suptitle("Transaction Amount Distribution: Fraud vs Legitimate",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/amount_distribution.png", dpi=150)
plt.show()

# %% ── 1d. Missing value heatmap ─────────────────────────────────── #
miss = df_raw.isnull().mean().sort_values(ascending=False)
miss_top = miss[miss > 0.1].head(40)

fig, ax = plt.subplots(figsize=(12, 5))
ax.barh(miss_top.index[::-1], miss_top.values[::-1], color="#C44E52", alpha=0.8)
ax.axvline(0.5, color="black", linestyle="--", label="50% threshold (drop)")
ax.set_xlabel("Missing Rate", fontsize=12)
ax.set_title("Top Columns by Missing Value Rate", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("reports/figures/missing_values.png", dpi=150)
plt.show()

print(f"\nColumns with >50% missing: {(miss > 0.5).sum()}")
print(f"Columns with >10% missing: {(miss > 0.1).sum()}")

# %% [markdown]
# ## 2. Data Preprocessing

# %% ── 2a. Clean and encode ───────────────────────────────────────── #
df_clean = preprocessor.clean(df_raw)
df_encoded = preprocessor.encode(df_clean)

print(f"After cleaning: {df_encoded.shape}")
print(f"\nMemory usage: {df_encoded.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

# %% ── 2b. Split ─────────────────────────────────────────────────── #
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split(df_encoded)
print(f"\nTrain: {X_train.shape}  |  Val: {X_val.shape}  |  Test: {X_test.shape}")
print(f"Train fraud rate: {y_train.mean():.4%}")

# %% [markdown]
# ## 3. Feature Engineering

# %% ── 3a. Build features on training data ───────────────────────── #
fe = FeatureEngineer(CONFIG)
X_train_fe = fe.fit_transform(X_train.assign(**{cfg["data"]["target_column"]: y_train.values}))
X_val_fe   = fe.transform(X_val)
X_test_fe  = fe.transform(X_test)

# Remove target from feature matrix if it leaked in
for col in [cfg["data"]["target_column"]]:
    for df in [X_train_fe, X_val_fe, X_test_fe]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

feature_names = list(X_train_fe.columns)
print(f"Features after engineering: {len(feature_names)}")

# New features created:
new_features = [c for c in feature_names if c not in list(X_train.columns)]
print(f"New engineered features ({len(new_features)}):")
for f in new_features:
    print(f"  + {f}")

# %% [markdown]
# ## 4. Class Imbalance — Strategy Comparison

# %% ── 4a. Visualise imbalance handling strategies ───────────────── #
strategies = {
    "Original": y_train.mean(),
    "SMOTE (10%)": 0.10,
    "ADASYN (10%)": 0.10,
    "SMOTETomek": 0.10,
    "class_weight": y_train.mean(),  # No resampling
}

fig, ax = plt.subplots(figsize=(10, 4))
colors = ["#C44E52" if v == y_train.mean() else "#55A868" for v in strategies.values()]
bars = ax.bar(strategies.keys(), [v * 100 for v in strategies.values()],
              color=colors, edgecolor="white", linewidth=1.5)
ax.set_ylabel("Fraud Rate (%)", fontsize=12)
ax.set_title("Imbalance Handling Strategies — Target Fraud Rate",
             fontsize=13, fontweight="bold")
for bar, val in zip(bars, strategies.values()):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{val:.2%}", ha="center", fontsize=10)
ax.axhline(y_train.mean() * 100, color="grey", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("reports/figures/imbalance_strategies.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Model Training
# Training order:
# 1. Logistic Regression (baseline)
# 2. XGBoost (primary tree model)
# 3. LightGBM (faster tree model)
# 4. Isolation Forest (unsupervised)

# %%
fraud_models = FraudDetectionModels(CONFIG)
fraud_models.train_all(
    X_train_fe, y_train,
    X_val_fe,   y_val,
)
fraud_models.save("models/")
print("\nAll models trained and saved.")

# %% [markdown]
# ## 6. Model Evaluation

# %% ── 6a. Score all models on the held-out test set ────────────── #
X_test_arr = X_test_fe.values

scores = {
    name: fraud_models.predict_proba(name, X_test_arr)
    for name in fraud_models.models
}

evaluator = ModelEvaluator(CONFIG)
results_df = evaluator.evaluate_all(scores, y_test.values)

print("\n" + "=" * 65)
print("TEST SET RESULTS — Primary Metric: PR-AUC")
print("=" * 65)
print(results_df[["pr_auc", "roc_auc", "recall", "precision", "f2",
                   "threshold", "total_cost"]].to_string())

# %% ── 6b. Visualise ─────────────────────────────────────────────── #
evaluator.plot_pr_curves(scores, y_test.values)
evaluator.plot_roc_curves(scores, y_test.values)
evaluator.plot_metric_comparison(results_df)

# Best model by PR-AUC
best_model = results_df["pr_auc"].idxmax()
print(f"\nBest model by PR-AUC: {best_model}")

evaluator.plot_confusion_matrix(
    y_test.values, scores[best_model], best_model
)
evaluator.plot_threshold_analysis(
    y_test.values, scores[best_model], best_model
)

# %% [markdown]
# ## 7. SHAP Explainability

# %%
explainer = ModelExplainer(CONFIG)
X_test_sample = X_test_arr[:1000]

# Build and compute SHAP for the best supervised model
for model_name in ["xgboost", "lightgbm"]:
    explainer.build_explainer(
        model_name,
        fraud_models.models[model_name],
        X_train_fe.values,
        feature_names,
    )
    explainer.compute_shap_values(model_name, X_test_arr)
    explainer.plot_feature_importance(model_name, X_test_arr, feature_names)
    explainer.plot_summary_beeswarm(model_name, X_test_arr, feature_names)

# Waterfall for a high-confidence fraud prediction
high_fraud_idx = np.where(scores[best_model] > 0.9)[0]
if len(high_fraud_idx) > 0:
    explainer.plot_waterfall(best_model, X_test_arr, feature_names,
                              sample_idx=high_fraud_idx[0])
    print(f"\nWaterfall explanation for transaction #{high_fraud_idx[0]}")
    print(f"  Fraud score: {scores[best_model][high_fraud_idx[0]]:.4f}")
    print(f"  Actual label: {'FRAUD' if y_test.values[high_fraud_idx[0]] == 1 else 'LEGIT'}")

# %% [markdown]
# ## 8. Production Readiness — Drift Monitoring

# %% ── 8a. Simulate drift ─────────────────────────────────────────── #
# In production, X_live would be the most recent day's transactions
np.random.seed(42)
n_live = 5000
X_live_sim = X_test_arr[:n_live].copy()
# Simulate a distribution shift in transaction amounts
amt_col = feature_names.index("TransactionAmt") if "TransactionAmt" in feature_names else 0
X_live_sim[:, amt_col] *= np.random.uniform(1.5, 2.5, n_live)

drift_df = explainer.compute_feature_drift(
    X_train_fe.values, X_live_sim, feature_names, top_n=15
)

print("\n" + "=" * 50)
print("DRIFT MONITORING REPORT")
print("=" * 50)
print(drift_df.head(15).to_string(index=False))
print("\nPSI > 0.2 = retrain | PSI 0.1–0.2 = monitor | PSI < 0.1 = stable")

# %% [markdown]
# ## 9. Summary & Production Deployment Notes

# %%
print("""
╔══════════════════════════════════════════════════════════════╗
║              PRODUCTION DEPLOYMENT CHECKLIST                  ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Inference                                                   ║
║  ├─ Real-time scoring: p50 latency target < 10ms             ║
║  ├─ Batch scoring: daily re-score for rule-based systems      ║
║  └─ Threshold: use cost-optimised value, NOT 0.5             ║
║                                                              ║
║  Monitoring                                                  ║
║  ├─ PSI on top-20 features — weekly                         ║
║  ├─ PR-AUC on labelled feedback — bi-weekly                  ║
║  └─ Alert if fraud capture rate drops > 5% from baseline    ║
║                                                              ║
║  Retraining                                                  ║
║  ├─ Trigger: PSI > 0.2 on any top-10 feature               ║
║  ├─ Trigger: Precision drop > 10% on live feedback          ║
║  └─ Schedule: full retrain quarterly minimum                ║
║                                                              ║
║  Explainability (regulatory)                                  ║
║  ├─ SHAP waterfall per flagged transaction                   ║
║  ├─ Top-3 SHAP features surfaced to review agent            ║
║  └─ Decision logged with timestamp + model version          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")

# Final results summary
print(f"Best model:    {best_model}")
print(f"PR-AUC:        {results_df.loc[best_model, 'pr_auc']:.4f}")
print(f"Recall:        {results_df.loc[best_model, 'recall']:.4f}  "
      f"(catching {results_df.loc[best_model, 'recall']:.1%} of all fraud)")
print(f"Precision:     {results_df.loc[best_model, 'precision']:.4f}")
print(f"F2 Score:      {results_df.loc[best_model, 'f2']:.4f}")
print(f"Threshold:     {results_df.loc[best_model, 'threshold']:.4f}  (cost-optimised)")
print(f"Expected Cost: ${results_df.loc[best_model, 'total_cost']:,}  (vs baseline: "
      f"${int(y_test.sum() * cfg['evaluation']['cost_matrix']['false_negative_cost']):,})")
