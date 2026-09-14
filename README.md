# Bank Marketing & Financial Data Analysis

Predict term-deposit subscription from bank telemarketing data using machine learning.

## Data source (Kaggle)

- **Kaggle dataset:** [`abdelazizsami/bank-marketing`](https://www.kaggle.com/datasets/abdelazizsami/bank-marketing) — mirror of the UCI Bank Marketing data
- **File used:** `bank-full.csv` — 45,211 records, 17 columns, 11.7% positive (subscribed)
- The loader tries in order: local CSV → Kaggle via `kagglehub` (cached after first download) → original UCI archive URL. Change `KAGGLE_DATASET` at the top of the script to use a different mirror.

## Project Overview

- **Engineered 5 composite features** from raw financial data to improve classifier performance
- **Evaluated SVM and Logistic Regression** using ROC-AUC, precision, recall, and F1-score
- **Identified top behavior predictors** driving subscription likelihood via statistical correlation analysis
- **Built Matplotlib dashboards** visualizing class imbalance and model performance to support data-driven decisions

## Composite Features Created

1. **Financial Health Score** - balance + housing loan + personal loan + default status
2. **Engagement Intensity** - campaign contacts + call duration + previous contacts
3. **Customer Lifetime Value (CLV) Proxy** - age-weighted stability + job stability + education
4. **Campaign Effectiveness Ratio** - prior outcome weighted by recency
5. **Digital Engagement Score** - contact-type preference + contact frequency

## Top Predictors Found (by |correlation| with subscription, real Kaggle data)

1. **duration** (corr ≈ 0.40) — last-contact duration (note: known only after contact, so treat with caution)
2. **engagement_intensity** (corr ≈ 0.30) — engineered composite
3. **campaign_effectiveness** (corr ≈ 0.25) — engineered composite

## Model Performance (verified run, `model_results.csv`; train capped at 20k rows for SVM speed)

| Model | ROC-AUC | Precision | Recall | F1-Score |
|-------|---------|-----------|--------|----------|
| Logistic Regression | 0.888 | 0.384 | 0.787 | 0.516 |
| SVM | 0.892 | 0.376 | 0.819 | 0.515 |

## Dashboards Generated

1. **Class Imbalance Analysis** (`class_imbalance_dashboard.png`) — target distribution, subscription rates by balance/age/campaign
2. **Model Performance Comparison** (`model_performance_dashboard.png`) — ROC curves, metric comparison, confusion matrices
3. **Feature Importance & Predictors** (`feature_importance_dashboard.png`) — LR coefficients, composite-feature correlations, top predictors

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python bank_marketing_analysis.py
# or
jupyter notebook bank_marketing_analysis.ipynb
```

## Project Structure

```
Bank_Marketing_Analysis/
├── bank_marketing_analysis.py        # Runnable script (Kaggle loader + full pipeline)
├── bank_marketing_analysis.ipynb     # Notebook version (same pipeline)
├── bank_marketing_analysis_executed.ipynb  # Executed notebook with outputs
├── requirements.txt
├── README.md
├── model_results.csv                 # LR vs SVM metrics
├── class_imbalance_dashboard.png
├── model_performance_dashboard.png
└── feature_importance_dashboard.png
```
