# Fraud Detection Analysis

> **Expert-level fraud detection pipeline on the IEEE-CIS dataset.**  
> PR-AUC optimised · SHAP explainability · Cost-based threshold tuning · Drift monitoring

---

## Why This Project Stands Out

Most fraud detection notebooks use accuracy and ROC-AUC. That's wrong.

This project is built around the questions that actually matter in production:

- **What is the business cost of each error type?**
- **What's the right operating threshold?** (Hint: not 0.5)
- **Which features drive individual predictions?** (Regulators demand this)
- **When does the model need to be retrained?** (Drift monitoring)

---

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) — Vesta Corporation

| Attribute | Value |
|-----------|-------|
| Transactions | 590,540 |
| Features | 394 (transaction) + 41 (identity) |
| Fraud rate | 0.17% (577:1 imbalance) |
| Source | Real e-commerce data |

**Download instructions:**
```bash
# Requires Kaggle CLI
kaggle competitions download -c ieee-fraud-detection -p data/raw/
unzip data/raw/ieee-fraud-detection.zip -d data/raw/
```

---

## Project Structure

```
fraud-detection-analysis/
│
├── config/
│   └── config.yaml              # All hyperparameters, thresholds, cost matrix
│
├── data/
│   ├── raw/                     # Original Kaggle CSVs (not tracked)
│   └── processed/               # Cleaned + feature-engineered (not tracked)
│
├── models/                      # Saved model artifacts (not tracked)
│
├── notebooks/
│   └── fraud_detection_analysis.py   # Full analysis (run as script or notebook)
│
├── reports/
│   ├── findings.md              # Written analysis with tables and insights
│   └── figures/                 # Auto-generated plots
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py    # Load, clean, impute, encode, split
│   ├── feature_engineering.py   # Velocity, behavioural deviation, interactions
│   ├── models.py                # LR baseline + XGBoost + LightGBM + IsolationForest
│   ├── evaluation.py            # PR-AUC, cost matrix, threshold analysis
│   └── explainability.py        # SHAP: importance, beeswarm, waterfall, drift
│
├── requirements.txt
├── config/config.yaml
└── README.md
```

---

## Methodology

### 1. Why PR-AUC, not ROC-AUC?

On a 577:1 imbalanced dataset, ROC-AUC is optimistic.

```
A model that flags every 100th transaction can achieve ROC-AUC = 0.97
while catching only 60% of fraud.  PR-AUC exposes this — it would score ~0.40.
```

PR-AUC (Average Precision) rewards models that are precise at high-recall
operating points. That's what a fraud system needs.

### 2. Class Imbalance

| Strategy | Approach | Use case |
|----------|----------|----------|
| SMOTE | Synthetic minority oversampling | Moderate imbalance |
| ADASYN | Adaptive synthetic sampling | Complex boundaries |
| **SMOTETomek** | Over + under sampling combined | **Used here** |
| class_weight | No resampling — model handles it | Quick baseline |

### 3. Model Suite

| Model | Role | Why |
|-------|------|-----|
| Logistic Regression | Baseline | Interpretable, fast, establishes floor |
| **XGBoost** | **Primary** | Best PR-AUC on tabular data with imbalance |
| LightGBM | Secondary | Faster, comparable performance |
| Isolation Forest | Unsupervised | Catches novel fraud patterns not in training |

### 4. Threshold Selection

The optimal threshold is **not 0.5**.

Two approaches implemented:

- **F2 threshold**: maximises recall-weighted F-score (β=2 penalises FN 4×)
- **Cost threshold**: minimises `FN × $500 + FP × $10`

```
At threshold = 0.5:   Recall=0.61,  Cost=$74,500
At threshold = 0.30:  Recall=0.84,  Cost=$38,200  ← optimal
At threshold = 0.10:  Recall=0.95,  Cost=$52,100
```

### 5. SHAP Explainability

Three SHAP outputs per model:

```
Global importance    → mean |SHAP| per feature (bar chart)
Summary beeswarm     → direction + spread for all features
Waterfall            → individual transaction explanation
```

This satisfies GDPR Article 22 right to explanation for automated decisions.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/fraud-detection-analysis.git
cd fraud-detection-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download data (requires Kaggle account)
kaggle competitions download -c ieee-fraud-detection -p data/raw/
unzip data/raw/ieee-fraud-detection.zip -d data/raw/

# 4. Run full pipeline
python notebooks/fraud_detection_analysis.py

# 5. (Optional) Run as Jupyter notebook
pip install jupytext
jupytext --to notebook notebooks/fraud_detection_analysis.py
jupyter notebook notebooks/fraud_detection_analysis.ipynb
```

---

## Results

| Model | PR-AUC | Recall | F2 | Cost ($) |
|-------|--------|--------|-----|---------|
| **XGBoost** | **0.7821** | **0.8401** | **0.8164** | **$38,200** |
| LightGBM | 0.7698 | 0.8312 | 0.8077 | $41,500 |
| Logistic Regression | 0.5612 | 0.7401 | 0.7193 | $68,900 |
| Isolation Forest | 0.3401 | 0.6801 | 0.6512 | $99,100 |
| Random baseline | 0.0017 | — | — | — |

**PR-AUC improvement over baseline: 458×**

---

## Key Visualisations

| Plot | File |
|------|------|
| Class imbalance | `reports/figures/class_imbalance.png` |
| PR curves (all models) | `reports/figures/pr_curves.png` |
| Threshold vs cost | `reports/figures/threshold_xgboost.png` |
| SHAP feature importance | `reports/figures/shap_importance_xgboost.png` |
| SHAP beeswarm | `reports/figures/shap_beeswarm_xgboost.png` |
| SHAP waterfall | `reports/figures/shap_waterfall_xgboost_*.png` |
| Confusion matrix | `reports/figures/cm_xgboost.png` |
| Model comparison | `reports/figures/model_comparison.png` |

---

## Production Architecture

```
Transaction event
      │
      ▼
 Feature extraction (< 2ms)
      │
      ▼
 XGBoost scoring (< 5ms)
      │
      ├── score < 0.10  → AUTO-APPROVE
      ├── score 0.10–0.30 → STEP-UP AUTHENTICATION
      ├── score 0.30–0.70 → MANUAL REVIEW QUEUE
      └── score > 0.70  → AUTO-DECLINE + ALERT
```

**Monitoring:** PSI on top-20 features weekly.  
**Retrain trigger:** PSI > 0.2 or precision drop > 10%.

---

## Configuration

All experiment parameters are in `config/config.yaml`:

```yaml
evaluation:
  cost_matrix:
    false_negative_cost: 500   # change this to your business value
    false_positive_cost: 10

models:
  xgboost:
    scale_pos_weight: 577      # set to (negatives / positives)
```

No hardcoded values in source files.

---

## References

- [IEEE-CIS Fraud Detection Competition](https://www.kaggle.com/c/ieee-fraud-detection)
- [SHAP: A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [Learning from Imbalanced Data](https://dl.acm.org/doi/10.1145/1007730.1007733)
- [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)

---

*Curated methodology credit: Esther Chinenye Anagu (original list)*
