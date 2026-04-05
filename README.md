# 📉 Customer Churn Prediction
### IBM Telco Customer Churn Dataset | End-to-End Machine Learning Project

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)](https://pandas.pydata.org/)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset Description](#-dataset-description)
- [Project Structure](#-project-structure)
- [Pipeline Summary](#-pipeline-summary)
- [Results](#-results)
- [Top Churn Drivers](#-top-churn-drivers)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
- [Using the Saved Model](#-using-the-saved-model)
- [Saved Artefacts](#-saved-artefacts)
- [Business Recommendations](#-business-recommendations)
- [Technologies Used](#-technologies-used)
- [Future Enhancements](#-future-enhancements)
- [Author](#-author)

---

## 🎯 Project Overview

Customer churn — the loss of clients or subscribers — is one of the most critical challenges
facing telecommunications companies. Acquiring a new customer costs **5–7× more** than
retaining an existing one, making early churn detection a high-value business problem.

This project builds a **complete, production-style machine learning pipeline** that:

- Explores and visualises the IBM Telco Customer Churn dataset end-to-end
- Engineers meaningful features from raw customer attributes
- Trains and compares multiple classification models
- Tunes the best model using cross-validated hyperparameter search
- Identifies the key drivers of churn using model interpretability techniques
- Packages everything into a reusable, saveable `sklearn` Pipeline

| Detail | Info |
|--------|------|
| **Dataset** | IBM Telco Customer Churn (Enriched — 33 columns) |
| **Task** | Binary Classification (Churn: Yes / No) |
| **Primary Metric** | ROC-AUC |
| **Secondary Metrics** | Recall, F1-Score (Churned class) |
| **Best Model** | Gradient Boosting Classifier (Tuned) |
| **Final AUC** | **0.8554** |
| **Platform** | Google Colab |

---

## 📊 Dataset Description

**File:** `Telco_customer_churn.csv`  
**Source:** [IBM Sample Datasets — Telco Customer Churn (Enriched)](https://www.ibm.com/communities/analytics/watson-analytics-blog/watson-analytics-use-case-for-hr-retaining-valuable-employees/)

### Key Facts

| Property | Value |
|----------|-------|
| Rows | 7,043 |
| Columns | 33 |
| Target Column | `Churn Label` (Yes/No) + `Churn Value` (0/1) |
| Missing Values | 11 in `Total Charges`, 5,174 in `Churn Reason` (expected) |
| Class Balance | 73.5% Retained / 26.5% Churned |

### Column Groups

| Group | Columns |
|-------|---------|
| **Customer Info** | CustomerID, Gender, Senior Citizen, Partner, Dependents |
| **Location** | City, Zip Code, Latitude, Longitude |
| **Services** | Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies |
| **Account** | Contract, Paperless Billing, Payment Method, Monthly Charges, Total Charges, Tenure Months |
| **Churn Info** | Churn Label, Churn Value, Churn Score, CLTV, Churn Reason |

> **Note:** This is the enriched IBM version with 33 columns — different from the standard
> 21-column Kaggle version. Key difference: target is `Churn Label` not `Churn`.

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── Telco_customer_churn.csv             ← Raw dataset
│
├── Customer_Churn_Prediction.ipynb      ← Main Colab notebook (all 7 phases)
│
├── churn_model_artefacts/               ← Saved model files
│   ├── churn_pipeline.pkl               ← Full fitted sklearn Pipeline
│   ├── feature_columns.json             ← Exact feature order (34 features)
│   ├── scaler.pkl                       ← Standalone StandardScaler
│   └── model_metadata.json             ← Model card / metadata
│
├── plots/                               ← Auto-generated visualisations
│   ├── churn_distribution.png
│   ├── numeric_distributions.png
│   ├── categorical_churn_rates.png
│   ├── correlation_heatmap.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── pr_curves.png
│   ├── model_comparison.png
│   ├── lr_coefficients.png
│   ├── tree_importances.png
│   ├── importance_heatmap.png
│   ├── churn_risk_profiles.png
│   ├── gridsearch_lr_heatmap.png
│   ├── learning_curves.png
│   ├── validation_curve.png
│   ├── final_pipeline_evaluation.png
│   └── batch_predictions.png
│
└── README.md                            ← This file
```

---

## 🔄 Pipeline Summary

The project is structured into **7 sequential phases**:

### Phase 1 — Project Setup & Data Loading
- Import all standard data science libraries (pandas, numpy, matplotlib, seaborn)
- Load dataset and perform initial shape/column inspection
- Quick structural audit: dtypes, nulls, duplicates, target distribution

### Phase 2 — Exploratory Data Analysis (EDA)
- Target variable distribution and class imbalance analysis
- KDE plots and box plots for all numeric features vs churn
- Churn rate bar charts for 10 categorical features
- Full correlation heatmap + top-12 feature correlation heatmap

### Phase 3 — Feature Engineering & Preprocessing
- Drop 13 irrelevant/leakage columns (geo, IDs, model-derived scores)
- Impute 11 missing `Total Charges` values with median
- Engineer 5 new features:
  - `Avg Monthly Spend` — spending intensity
  - `Tenure Group` — customer lifecycle bin
  - `Num Services` — number of add-on services
  - `Has Streaming` — streaming flag
  - `No Protection` — high-risk flag
- Binary encode Yes/No columns
- One-hot encode multi-category columns
- StandardScaler on numeric features
- 80/20 stratified train/test split → **5,634 train / 1,409 test**

### Phase 4 — Model Training, Evaluation & Comparison

| Model | ROC-AUC | Recall (Churn) | F1 (Churn) |
|-------|---------|----------------|------------|
| Logistic Regression | 0.8492 | High | Good |
| Random Forest | 0.8372 | Moderate | Good |
| Gradient Boosting | 0.8437 | Moderate | Good |

All models use `class_weight='balanced'` to handle the 73/27 imbalance.  
Evaluated with: ROC curves, Precision-Recall curves, Confusion matrices, 5-Fold CV.

### Phase 5 — Feature Importance & Business Insights
- Logistic Regression coefficient plot (signed — direction matters)
- Random Forest MDI importance (top 15 features)
- Gradient Boosting gain-based importance (top 15 features)
- Combined rank-aggregated importance heatmap (top 20 features)
- Churn risk profile deep-dives for top 6 drivers
- Business recommendations table + estimated revenue impact

### Phase 6 — Hyperparameter Tuning

| Model | Method | Baseline AUC | Tuned AUC | Improvement |
|-------|--------|-------------|-----------|-------------|
| Logistic Regression | GridSearchCV | 0.8492 | 0.8495 | +0.03 pp |
| Gradient Boosting | RandomizedSearchCV | 0.8437 | **0.8551** | **+1.14 pp** |

Best GB params: `n_estimators=100, learning_rate=0.05, max_depth=4, subsample=0.70`

Also includes:
- GridSearch AUC heatmap (C × penalty)
- Learning curves — train/val gap diagnosis
- Validation curve — optimal n_estimators

### Phase 7 — Final Pipeline, Model Saving & Prediction
- Full `preprocess_raw()` function handling raw CSV → model-ready features
- `sklearn.Pipeline` wrapping StandardScaler + GradientBoostingClassifier
- Save/load with `joblib` (pipeline, scaler, features, metadata)
- `predict_churn()` function for single-customer scoring with risk tier
- Batch prediction with risk segmentation (Low / Medium / High)
- Full project conclusion and results summary

---

## 📈 Results

### Final Model Performance

| Metric | Value |
|--------|-------|
| **ROC-AUC** | **0.8554** |
| **Model** | Gradient Boosting Classifier (Tuned) |
| **Test Set Size** | 1,409 customers |
| **Threshold** | 0.50 (adjustable) |

### Model Comparison — All Phases

| Model | ROC-AUC | Notes |
|-------|---------|-------|
| Logistic Regression (Baseline) | 0.8492 | Strong interpretable baseline |
| Logistic Regression (Tuned) | 0.8495 | C=0.1, L2 penalty |
| Random Forest (Baseline) | 0.8372 | 200 trees, balanced weights |
| Gradient Boosting (Baseline) | 0.8437 | 200 trees, lr=0.10 |
| **Gradient Boosting (Tuned) ★** | **0.8554** | **Final production model** |

### Risk Tier Segmentation (Test Set)

| Risk Tier | Churn Prob Range | Customer Action |
|-----------|-----------------|-----------------|
| 🔴 High Risk | ≥ 0.75 | Immediate retention outreach |
| 🟡 Medium Risk | 0.45 – 0.74 | Targeted offers & monitoring |
| 🟢 Low Risk | < 0.45 | Standard engagement |

---

## 🔍 Top Churn Drivers

| Rank | Feature | Churn Rate | Business Action |
|------|---------|-----------|-----------------|
| 1 | **Month-to-month contract** | ~43% | Offer discounted annual upgrades at month 3, 6, 9 |
| 2 | **Fiber optic internet** | ~42% | Investigate quality issues; offer loyalty credits |
| 3 | **Tenure < 12 months** | ~48% | 90-day onboarding programme & check-in calls |
| 4 | **Electronic check payment** | ~45% | Incentivise switch to auto-pay with monthly discount |
| 5 | **No dependents** | ~33% | Develop family bundle packages |
| 6 | **No security / tech add-ons** | ~42% | Free 3-month add-on trial for at-risk customers |

### Top Retention Factors (Protective)

| Feature | Effect |
|---------|--------|
| Two-year contract | Strongest single retention signal |
| Long tenure (> 48 months) | Loyalty compounds over time |
| Has dependents | Family plans are stickier |
| No internet service | Phone-only customers rarely churn |
| Online Security subscribed | Higher engagement = lower churn |

---

## 🛠 Installation & Setup

### Option A — Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `Customer_Churn_Prediction.ipynb`
3. Upload `Telco_customer_churn.csv` via the Files panel (left sidebar)
4. Run all cells top to bottom (`Runtime → Run all`)

All required libraries are pre-installed in Colab. No additional setup needed.

### Option B — Local Environment

```bash
# 1. Clone the repository
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook Customer_Churn_Prediction.ipynb
```

### Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
joblib>=1.3.0
scipy>=1.11.0
```

---

## ▶️ How to Run

### In Google Colab

```
Runtime → Run all   (or Ctrl+F9)
```

The notebook is fully sequential — run phases 1 through 7 in order.
Each phase depends on variables created in the previous phase.

### Running Individual Phases

| Phase | What to run | Dependencies |
|-------|------------|--------------|
| Phase 1 | Cells 1.1 – 1.3 | None |
| Phase 2 | Cells 2.1 – 2.6 | Phase 1 |
| Phase 3 | Cells 3.1 – 3.7 | Phase 1 + 2 |
| Phase 4 | Cells 4.1 – 4.9 | Phase 3 |
| Phase 5 | Cells 5.1 – 5.6 | Phase 4 |
| Phase 6 | Cells 6.1 – 6.9 | Phase 4 + 5 |
| Phase 7 | Cells 7.1 – 7.7 | Phase 6 |

> ⚠️ **Important:** If your Colab session disconnects and restarts, re-run from Phase 1.
> All variables (DataFrames, models, scalers) are in-memory only.

---

## 🔮 Using the Saved Model

### Load and Predict on New Customers

```python
import joblib
import json
import pandas as pd

# Load artefacts
pipeline = joblib.load('churn_model_artefacts/churn_pipeline.pkl')
features = json.load(open('churn_model_artefacts/feature_columns.json'))

# Define a new customer (raw CSV format)
new_customer = {
    'Gender'           : 'Male',
    'Senior Citizen'   : 'No',
    'Partner'          : 'No',
    'Dependents'       : 'No',
    'Tenure Months'    : 3,
    'Phone Service'    : 'Yes',
    'Multiple Lines'   : 'No',
    'Internet Service' : 'Fiber optic',
    'Online Security'  : 'No',
    'Online Backup'    : 'No',
    'Device Protection': 'No',
    'Tech Support'     : 'No',
    'Streaming TV'     : 'Yes',
    'Streaming Movies' : 'Yes',
    'Contract'         : 'Month-to-month',
    'Paperless Billing': 'Yes',
    'Payment Method'   : 'Electronic check',
    'Monthly Charges'  : 95.70,
    'Total Charges'    : 287.10,
}

# Use the predict_churn() function from Phase 7
result = predict_churn(new_customer, pipeline=pipeline)

print(f"Churn Probability : {result['churn_probability']:.2%}")
print(f"Prediction        : {'CHURN' if result['churn_prediction'] else 'RETAIN'}")
print(f"Risk Tier         : {result['risk_tier']}")
print(f"Top Risk Factors  : {result['top_risk_factors'][:3]}")
```

### Expected Output

```
Churn Probability : 78.34%
Prediction        : CHURN
Risk Tier         : 🔴 HIGH RISK
Top Risk Factors  : ['Contract_Month-to-month', 'Tenure Months', 'Internet Service_Fiber optic']
```

### Batch Scoring

```python
# Score a DataFrame of new customers
df_new = pd.read_csv('new_customers.csv')
df_processed = preprocess_raw(df_new)
probabilities = pipeline.predict_proba(df_processed)[:, 1]
predictions   = (probabilities >= 0.50).astype(int)
```

---

## 💾 Saved Artefacts

All model files are saved to `churn_model_artefacts/`:

| File | Description | Load With |
|------|-------------|-----------|
| `churn_pipeline.pkl` | Complete sklearn Pipeline (Scaler + GB Model) | `joblib.load()` |
| `feature_columns.json` | Ordered list of 34 training features | `json.load()` |
| `scaler.pkl` | Standalone StandardScaler for numeric features | `joblib.load()` |
| `model_metadata.json` | AUC score, best params, dataset info | `json.load()` |

### model_metadata.json Contents

```json
{
  "model_name"    : "Gradient Boosting Classifier (Tuned)",
  "roc_auc_test"  : 0.8554,
  "avg_precision" : 0.xxxx,
  "n_features"    : 34,
  "train_rows"    : 5634,
  "test_rows"     : 1409,
  "best_params"   : {
    "n_estimators"      : 100,
    "learning_rate"     : 0.05,
    "max_depth"         : 4,
    "subsample"         : 0.70,
    "min_samples_split" : 10
  },
  "target"  : "Churn Value (0=Retained, 1=Churned)",
  "dataset" : "IBM Telco Customer Churn (Enriched)"
}
```

---

## 💡 Business Recommendations

Based on model insights, the following retention strategies are recommended:

### Immediate Actions (High Impact)

**1. Contract Upgrade Campaign**
> Target all month-to-month customers between month 3–9 with a
> personalised offer to upgrade to a 1-year contract at a 10–15% discount.
> Expected impact: reduce churn in this segment from 43% → ~25%.

**2. Fiber Optic Loyalty Programme**
> Fiber users churn at 2× the rate of DSL. Proactively survey fiber
> customers at month 6 and 12. Offer service credits to dissatisfied customers
> before they initiate cancellation.

**3. New Customer Onboarding (First 90 Days)**
> Customers in tenure month 1–3 are the highest-risk cohort (~48% churn).
> Implement a structured onboarding: welcome call at day 7, usage review at
> day 30, and a satisfaction survey at day 60.

### Medium-Term Actions

**4. Auto-Pay Incentive**
> Electronic check users have 45% churn rate vs 15% for auto-pay customers.
> Offer a $5/month discount for switching to bank transfer or credit card
> auto-payment.

**5. Add-On Bundle Trial**
> Customers with no security or tech add-ons have significantly higher churn.
> Offer a free 3-month trial of the Online Security + Tech Support bundle
> to customers flagged as medium/high risk by the model.

### Estimated Revenue Impact

```
Total churned customers (dataset)   : 1,869
Model recall on churned class       : ~70%+
Customers detected before churn     : ~1,308
Assumed retention success rate      : 30%
Customers saved per cycle           : ~392
Average monthly charge              : $64.76
Monthly revenue retained            : ~$25,386
Annual revenue retained             : ~$304,632
```

---

## 🧰 Technologies Used

| Library | Version | Purpose |
|---------|---------|---------|
| `Python` | 3.10+ | Core language |
| `pandas` | 2.x | Data manipulation |
| `numpy` | 1.24+ | Numerical computing |
| `matplotlib` | 3.7+ | Visualisation |
| `seaborn` | 0.12+ | Statistical plots |
| `scikit-learn` | 1.3+ | ML models, pipelines, metrics |
| `joblib` | 1.3+ | Model serialisation |
| `scipy` | 1.11+ | Statistical distributions (tuning) |
| `Google Colab` | — | Cloud notebook environment |

---

## 🚀 Future Enhancements

| Enhancement | Tool / Method | Priority |
|-------------|--------------|----------|
| SHAP explainability | `shap` library | 🔴 High |
| Handle imbalance with SMOTE | `imbalanced-learn` | 🟡 Medium |
| XGBoost / LightGBM comparison | `xgboost`, `lightgbm` | 🟡 Medium |
| REST API for real-time scoring | `FastAPI` + `Uvicorn` | 🟡 Medium |
| Model drift monitoring | `Evidently AI` | 🟢 Low |
| AutoML baseline | `PyCaret` | 🟢 Low |
| Threshold optimisation | Youden's J / F1 max | 🔴 High |
| Customer Lifetime Value integration | Feature addition | 🟡 Medium |

---

## 📊 Visualisations Generated

The notebook automatically saves 16 plots:

| Plot | Phase | Description |
|------|-------|-------------|
| `churn_distribution.png` | 2 | Bar + pie chart of churn split |
| `numeric_distributions.png` | 2 | KDE + boxplots for 4 numeric features |
| `categorical_churn_rates.png` | 2 | Churn rate % for 10 categorical features |
| `correlation_heatmap.png` | 2 | Full + top-12 correlation heatmaps |
| `roc_curves.png` | 4 | Overlapping ROC curves — all 3 models |
| `confusion_matrices.png` | 4 | 3 confusion matrices side-by-side |
| `pr_curves.png` | 4 | Precision-Recall curves — all 3 models |
| `model_comparison.png` | 4 | Grouped bar chart — all key metrics |
| `lr_coefficients.png` | 5 | Signed coefficient plot (churn vs retention) |
| `tree_importances.png` | 5 | RF + GB importance bars side-by-side |
| `importance_heatmap.png` | 5 | 3-model importance heatmap (top 20) |
| `churn_risk_profiles.png` | 5 | Deep-dive churn rates for top 6 factors |
| `gridsearch_lr_heatmap.png` | 6 | CV AUC heatmap: C × penalty |
| `learning_curves.png` | 6 | Train/Val AUC vs training size |
| `validation_curve.png` | 6 | AUC vs n_estimators |
| `final_pipeline_evaluation.png` | 7 | Final ROC + CM + before/after comparison |
| `batch_predictions.png` | 7 | Probability histogram + risk tier distribution |

---

## 👤 Author

**Neel**
Final Year B.E. Computer Science Engineering Student
Gujarat, India

- 🎓 Graduating: May 2026
- 💼 Targeting: Data Analytics & Data Science roles
- 🛠 Skills: Python · SQL · Power BI · Tableau · Excel · Machine Learning

---

## 📄 License

This project is for educational purposes. The dataset is provided by IBM and is freely
available for non-commercial use.

---

## 🙏 Acknowledgements

- **IBM** for providing the Telco Customer Churn dataset
- **Scikit-learn** documentation and community
- **Google Colab** for the free GPU/CPU environment

---

*Built with ❤️ as a complete end-to-end Data Science portfolio project.*
