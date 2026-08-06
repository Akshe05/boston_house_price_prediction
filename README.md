# Boston House Price Prediction

A regression project that predicts median house prices in Boston suburbs using the classic Boston Housing dataset, comparing Linear Regression, Decision Tree, and Gradient Boosting models.

## Project Overview

- **Goal:** Build a robust regression model that accurately predicts house prices based on features like crime rate, number of rooms, and neighborhood characteristics.
- **Dataset:** 506 records, 13 features + 1 target (`MEDV` — median home value in $1000s).
- **Approach:** EDA → preprocessing → train 3 models → evaluate with cross-validation → hyperparameter tuning → final evaluation.

## Dataset

The dataset includes attributes such as:

| Feature | Description |
|---|---|
| CRIM | Per-capita crime rate by town |
| RM | Average number of rooms per dwelling |
| LSTAT | % lower status of the population |
| PTRATIO | Pupil-teacher ratio by town |
| MEDV | Median home value in $1000s (target) |

*(Full feature list in the dataset file.)*

**Note:** This dataset is a well-known benchmark but was removed from `scikit-learn` in later versions due to ethical concerns around one feature encoding a racial demographic statistic tied to historically discriminatory housing policy. It's used here purely for regression-learning purposes on a raw CSV source.

## Exploratory Data Analysis

- **Strongest positive predictor:** `RM` (rooms) — correlation of 0.70 with price.
- **Strongest negative predictor:** `LSTAT` (% lower-status population) — correlation of -0.74 with price.
- **Data quirk found:** 16 houses (~3%) have `MEDV` exactly capped at 50 — a known artifact of how the data was originally collected, not a data error.

## Methodology

1. **Preprocessing:** 80/20 train-test split, features standardized with `StandardScaler`.
2. **Models trained:** Linear Regression, Decision Tree Regressor, Gradient Boosting Regressor.
3. **Validation:** 5-fold cross-validation used to catch overfitting rather than trusting a single train/test split.
4. **Tuning:** `GridSearchCV` over `n_estimators`, `learning_rate`, `max_depth`, and `min_samples_split` for Gradient Boosting.

## Results

| Model | Test R² | 5-Fold CV Mean R² |
|---|---|---|
| Linear Regression | 0.669 | 0.724 |
| Decision Tree | 0.858 | 0.669 (overfit on single split) |
| **Gradient Boosting (tuned)** | **0.905** | **0.853** |

**Best hyperparameters found:** `learning_rate=0.05`, `max_depth=3`, `min_samples_split=5`, `n_estimators=300`

**Final model performance on unseen test data:**
- RMSE: ~$2,640
- R²: 0.905 (explains 90.5% of price variation)
- Residuals: randomly scattered around zero, indicating no systematic bias

## Key Finding

Cross-validation revealed that the Decision Tree's strong single-split score (0.858) was misleading — its true average performance (0.669) was actually *worse* than Linear Regression, due to overfitting. Gradient Boosting proved to be the most reliable model, consistently explaining ~85% of price variation across different data splits, because it captures non-linear interactions between features (e.g., the effect of room count varies with neighborhood crime rate) that Linear Regression cannot represent.

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python boston_house.py
```

## Project Structure

```
.
├── boston_house.py           # Main analysis and modeling script
├── boston_house_prices.csv   # Dataset
└── README.md
```
