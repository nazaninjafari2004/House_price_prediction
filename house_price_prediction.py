# House Price Prediction
# Machine Learning Regression Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score 
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV

# ==============================
# 1. Load Dataset
# ==============================

df = pd.read_csv("data/house_prices_practice.csv")

# ==============================
# 2. Initial Data Inspection
# ==============================

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum()) 

# ==============================
# 3. Exploratory Data Analysis
# ==============================

# Price Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["SalePrice_USD"], kde=True)
plt.title("House Price Distribution")
plt.xlabel("Sale Price (USD)")
plt.ylabel("Frequency")
plt.show()

# Area vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Area_sqft",
    y="SalePrice_USD"
)
plt.title("House Area vs Sale Price")
plt.xlabel("Area (sqft)")
plt.ylabel("Sale Price (USD)")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 7))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.show()

# ==============================
# 4. Separate Features and Target
# ==============================

X = df.drop("SalePrice_USD", axis=1)

y = df["SalePrice_USD"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==============================
# 5. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==============================
# 6. Identify Feature Types
# ==============================

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\nNumeric Features:", numeric_features)
print("Categorical Features:", categorical_features)

# ==============================
# 7. Numeric Preprocessing
# ==============================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# ==============================
# 8. Categorical Preprocessing
# ==============================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# ==============================
# 9. Column Transformer
# ==============================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==============================
# 10. Define Machine Learning Models
# ==============================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        random_state=42
    )
}

# ==============================
# 11. Train Models
# ==============================

trained_models = {}

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    print(f"{name} trained successfully!")
    
    # ==============================
# 12. Model Evaluation
# ==============================

results = []

for name, model in trained_models.items():

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.sort_values(by="R2 Score", ascending=False))

# ==============================
# 13. Model Comparison Plot
# ==============================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2 Score"
)

plt.title("Model Performance Comparison")
plt.ylabel("R2 Score")
plt.xlabel("Regression Model")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

overfitting_results = []

for name, model in trained_models.items():
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)

    overfitting_results.append({
        "Model": name,
        "Train R2": train_r2,
        "Test R2": test_r2,
        "R2 Gap": train_r2 - test_r2
    })

overfitting_df = pd.DataFrame(overfitting_results)

print("\nOverfitting Analysis:")
print(overfitting_df)


cv_results = []

for name, model in trained_models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    cv_results.append({
        "Model": name,
        "CV Mean R2": scores.mean(),
        "CV Std": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

print("\nCross Validation Results:")
print(cv_df.sort_values(by="CV Mean R2", ascending=False))

rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state=42))
    ]
)

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation R2:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred_best = best_model.predict(X_test)

best_mae = mean_absolute_error(y_test, y_pred_best)
best_rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
best_r2 = r2_score(y_test, y_pred_best)

print("\nTuned Random Forest Test Results:")
print("MAE:", best_mae)
print("RMSE:", best_rmse)
print("R2 Score:", best_r2)

# Save Final Model

final_model = trained_models["Linear Regression"]

joblib.dump(
    final_model,
    "house_price_model_final.pkl"
)

print("\nFinal Model Saved Successfully!")

# Load Saved Model

loaded_model = joblib.load("house_price_model_final.pkl")

print("\nSaved Model Loaded Successfully!")

# Predict New House Price

new_house = pd.DataFrame({
    "Area_sqft": [2000],
    "Bedrooms": [3],
    "Bathrooms": [2],
    "HouseAge": [10],
    "LotSize_sqft": [5000],
    "Quality": [7],
    "Location": ["Suburban"],
    "Garage": [1],
    "Renovated": [0]
})

predicted_price = loaded_model.predict(new_house)

print("\nPredicted House Price:")
print(f"${predicted_price[0]:,.2f}")

# Save Test Predictions to CSV

predictions_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": final_model.predict(X_test)
})

predictions_df["Prediction Error"] = (
    predictions_df["Actual Price"] -
    predictions_df["Predicted Price"]
)

predictions_df.to_csv(
    "house_price_predictions.csv",
    index=False
)

print("\nTest Predictions Saved Successfully!")

# Main Function

def main():
    print("\nHouse Price Prediction Project")
    print("Project completed successfully!")


if __name__ == "__main__":
    main()