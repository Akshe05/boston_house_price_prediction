import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV

pd.set_option('display.width', 150)
pd.set_option('display.max_columns', None)

# Option A: raw string (add r before the quote)
df = pd.read_csv(r"C:\Users\Akshetha\PycharmProjects\PythonProject37\house_price_prediction\boston_house_prices.csv",skiprows=1)

print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df.info())
print(df.describe())

plt.figure(figsize=(8,5))
sns.histplot(df['MEDV'], kde=True,bins=30)
plt.title("Distribution of house prices (MEDV)")
plt.xlabel("Price ($1000s)")
plt.show()

corr=df.corr()
print(corr['MEDV'].sort_values(ascending=False))
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

#%% Boxplots to spot outliers
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
for i, col in enumerate(df.columns):
    sns.boxplot(y=df[col], ax=axes[i // 4, i % 4])
plt.tight_layout()
plt.show()

#%% Check the MEDV=50 cap issue
capped = (df['MEDV'] == 50.0).sum()
print(f"Number of houses at exactly MEDV=50: {capped}")

#%% Train/test split
X = df.drop('MEDV', axis=1)
y = df['MEDV']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

#%% Scale features (important for Linear Regression, less so for tree models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#%% Initialize models
lr_model=LinearRegression()
dt_model=DecisionTreeRegressor(random_state=42)
gb_model=GradientBoostingRegressor(random_state=42)

#%% Train each model
lr_model.fit(X_train_scaled,y_train)
dt_model.fit(X_train_scaled,y_train)
gb_model.fit(X_train_scaled,y_train)
print("all 3 models trained")

#%% Predict on test set
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_dt = dt_model.predict(X_test_scaled)
y_pred_gb = gb_model.predict(X_test_scaled)

print("Predictions generated for all 3 models.")
print("Sample LR predictions:", y_pred_lr[:5])
print("Sample actual values:", y_test[:5].values)

models={"Linear Regression":y_pred_lr,
        "Decision Tree": y_pred_dt,
        "Gradient Boosting": y_pred_gb
        }

for name, preds in models.items():
    mse=mean_squared_error(y_test,preds)
    rmse=mse**0.5
    r2=r2_score(y_test,preds)
    print(F"{name}: MSE={mse:.2f}, RMSE={rmse:.2f}, R2={r2:.3f}")

for name, model in [("Linear Regression", lr_model), ("Decision Tree", dt_model), ("Gradient Boosting", gb_model)]:
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    print(f"{name}: CV R² scores = {np.round(scores, 3)}, Mean = {scores.mean():.3f}")

param_grid={'n_estimators':[100,200,300],'learning_rate':[0.01,0.05,0.1],'max_depth':[2,3,4],'min_samples_split':[2,5]}
grid_search=GridSearchCV(estimator=GradientBoostingRegressor(random_state=42),param_grid=param_grid,cv=5,scoring='r2',n_jobs=-1)
grid_search.fit(X_train_scaled,y_train)
print("Best parameters:",grid_search.best_params_)
print("Best CV R2 score:",grid_search.best_score_)

best_gb_model = grid_search.best_estimator_
y_pred_best = best_gb_model.predict(X_test_scaled)
final_mse = mean_squared_error(y_test, y_pred_best)
final_rmse = final_mse ** 0.5
final_r2 = r2_score(y_test, y_pred_best)
print(f"Final Tuned Model — MSE: {final_mse:.2f}, RMSE: {final_rmse:.2f}, R²: {final_r2:.3f}")

residuals = y_test - y_pred_best

plt.figure(figsize=(8, 5))
plt.scatter(y_pred_best, residuals, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Predicted Price")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot")
plt.show()