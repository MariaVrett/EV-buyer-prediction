# Electric Vehicle Purchase Prediction & Customer Segmentation

Machine learning analysis of prospective EV buyers (`Will_Buy_EV`) evaluated by **ROC-AUC** on Kaggle.

## Part A — Supervised Learning Summary

- **Dataset:** 668,665 training rows, 286,571 test rows, 13 features, 0 missing values (~17.5% positive class).
- **Notebook:** [`notebooks/01_partA_ev_classification.ipynb`](notebooks/01_partA_ev_classification.ipynb)
- **Best Single Model (5-Fold CV):** XGBoost (ROC-AUC = `0.94188`)
- **Final 3-Model Ensemble (5-Fold CV):** Weighted Logit Blend (weights `<LGB, XGB, CAT>`) — ROC-AUC = `0.942015`, PR-AUC = `0.757078`, Best-F1 = `0.7176` (threshold `0.353`)
- **Submission File:** [`outputs/submission_3model_ensemble.csv`](outputs/submission_3model_ensemble.csv)

## Key Figures

### Exploratory Data Analysis
![EV Purchase Rate by Categorical Features](figures/fig_eda_categoricals.png)
![Numeric Distributions and Target Balance](figures/fig_eda_numerics.png)
![Correlation Matrix](figures/fig_eda_correlation.png)

### Model Evaluation (5-Fold OOF)
![ROC and Precision-Recall Curves](figures/fig_roc_pr_curves.png)
![Confusion Matrices](figures/fig_confusion_matrices.png)

### Explainability (SHAP)
![SHAP Feature Importance](figures/fig_shap_bar.png)
![SHAP Beeswarm Summary](figures/fig_shap_beeswarm.png)
![SHAP Dependence Plots](figures/fig_shap_dependence.png)

## Data Setup

Raw competition files (`train.csv`, `test.csv`, `sample_submission.csv`) are excluded from this repository. Download them from the Kaggle competition page and place them in the project root before re-running the notebook.
