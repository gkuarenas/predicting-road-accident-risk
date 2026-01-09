# Predicting Road Accident Risk (Kaggle Playground Series S5E10)

## Overview
This repository contains a Kaggle Notebook workflow for predicting **road accident risk** using structured tabular data. It includes exploratory data analysis (EDA), light feature engineering, categorical encoding, model training, and generation of a `submission.csv` file.

This work was prepared for submission to:

Predicting Road Accident Risk Kaggle Playground Series (Season 5, Episode 10)
https://www.kaggle.com/competitions/playground-series-s5e10

---

## Notebook contents
The notebook (`predicting-road-accident-risk-1.ipynb`) follows this pipeline:

1. **Load data** (`train.csv`, `test.csv`)
2. **Exploratory Data Analysis (EDA)**
3. **Feature engineering**
4. **Data preparation** (one-hot encoding)
5. **Model training + hyperparameter search**
6. **Prediction + submission file export**

---

## EDA highlights
### General data inspection
- Dataset preview (`head` / `tail`)
- Schema and dtypes (`info`)
- Missing values check (`isnull().sum()`)
- Summary statistics for numerical features (`describe`)

### Numerical feature analysis
- Pairwise relationships via `seaborn.pairplot`
- Distribution plots via histograms
- Correlation analysis:
  - correlation matrix (`corr`)
  - triangular masked correlation heatmap for readability

### Categorical feature analysis
- Count plots for category frequencies, including:
  - `road_type`, `lighting`, `weather`, `road_signs_present`, `public_road`, `time_of_day`, `holiday`, `school_season`
- Violin plots to compare `accident_risk` distributions across categories for the same set of features

---

## Feature engineering
The notebook adds interaction/composite features based on the numerical columns (examples shown in the code):
- `speed_limit_curvature` (interaction term)
- `num_accidents_curvature` (combined signal)
- a higher-order interaction feature combining accident counts, speed limit, and curvature

The same engineered features are applied to both train and test.

---

## Data preparation
- Numerical features are kept as-is (plus engineered features).
- Categorical features are one-hot encoded using `pandas.get_dummies`.
  - The notebook focuses encoding on a subset of categorical columns in train (e.g., `lighting`, `weather`, `holiday`) and applies compatible encoding steps to test.

---

## Machine learning used
### Model
- **LightGBM Regressor** (`LGBMRegressor`) for predicting a continuous `accident_risk` target.

### Hyperparameter search
- **RandomizedSearchCV** with 5-fold cross-validation (`cv=5`) over a parameter grid including:
  - `boosting_type`, `num_leaves`, `max_depth`, `learning_rate`, `n_estimators`,
  - `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`

The best parameters from cross-validation are used to fit the final model, then predictions are generated for the test set.

---

## Output
- Produces a `submission.csv` file with:
  - `id`
  - `target` (predicted accident risk)

---

## Notes / limitations
- This notebook trains using cross-validation during hyperparameter search, then fits a final model on the full training data.
- Results can vary depending on random seeds and parameter search settings.
- If you modify the set of encoded categorical columns, ensure train/test columns remain aligned after one-hot encoding.

---
