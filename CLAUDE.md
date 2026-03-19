# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an IIITB Group Assignment 2 — **Fraudulent Claim Detection** using machine learning on insurance claims data (`insurance_claims.csv`, 1000 rows × 40 columns). The work is done entirely in `Fraudulent_Claim_Detection_Starter.ipynb`.

## Running the Notebook

```bash
# Launch Jupyter
jupyter notebook Fraudulent_Claim_Detection_Starter.ipynb

# Or with JupyterLab
jupyter lab Fraudulent_Claim_Detection_Starter.ipynb
```

## Assignment Pipeline (ordered notebook sections)

1. **Data Preparation** — Load `insurance_claims.csv`, inspect shape, columns, dtypes
2. **Data Cleaning** — Handle nulls, drop empty/identifier columns, remove invalid rows (e.g. negative values where only positive expected), fix date columns to `datetime`
3. **Train-Validation Split** — 70/30 stratified split on target `fraud_reported` (values: `'Y'`/`'N'`)
4. **EDA on Training Data** — Univariate (numerical distributions), correlation heatmap, class balance check, bivariate (target likelihood per categorical level, numerical vs target boxplots)
5. **Feature Engineering**:
   - Oversample minority class with `RandomOverSampler` (from `imblearn`)
   - Derive new features from `policy_bind_date` / `incident_date`
   - Drop high-correlation and low-predictive-power columns
   - Combine low-frequency categorical levels
   - `pd.get_dummies` for categoricals (apply consistently to train & validation)
   - Encode target: `'Y'` → 1, `'N'` → 0
   - Scale numerics with `StandardScaler` (fit on train, transform both)
6. **Model Building**:
   - **Logistic Regression**: RFECV for feature selection → `statsmodels.Logit` → p-value/VIF checks → cutoff optimisation via sensitivity-specificity and precision-recall curves
   - **Random Forest**: base model → feature importance filtering → retrain → cross-validation → GridSearchCV hyperparameter tuning
7. **Evaluation**: Apply both final models to validation data; report accuracy, sensitivity, specificity, precision, recall, F1 for each

## Key Libraries

```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                              precision_recall_curve, roc_curve, auc)
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from imblearn.over_sampling import RandomOverSampler
```

## Target Variable

`fraud_reported`: `'Y'` (fraudulent) / `'N'` (legitimate). The positive/event class is `'Y'`. Class imbalance is expected — use stratified split and oversampling.

## Data Notes

- Column `_c39` is entirely empty — drop it
- `policy_bind_date` and `incident_date` are stored as strings — convert to `datetime`
- `policy_number`, `insured_zip`, `incident_location` are identifier-like — candidates for removal
- `collision_type` contains `'?'` as a missing value indicator
