import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ۱. ساخت پوشه‌های خروجی در صورت نبودن
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """اضافه کردن ویژگی‌های جدید بدون نشت داده"""
    df = df.copy()
    df["Area_to_Lot_Ratio"] = df["Area_sqft"] / df["LotSize_sqft"]
    df["Bath_per_Bed"] = df["Bathrooms"] / df["Bedrooms"]
    return df


def build_preprocessor():
    """ساخت پایپ‌لاین پیش‌پردازش جداگانه برای داده‌های عددی، ترتیبی و اسمی"""
    numeric_features = [
        "Area_sqft", "Bedrooms", "Bathrooms", "HouseAge",
        "LotSize_sqft", "Area_to_Lot_Ratio", "Bath_per_Bed"
    ]
    ordinal_features = ["Quality"]
    nominal_features = ["Location", "Garage", "Renovated"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    ordinal_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["Basic", "Average", "Good", "Excellent"]],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
        ("scaler", StandardScaler())
    ])

    nominal_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("ord", ordinal_transformer, ordinal_features),
        ("nom", nominal_transformer, nominal_features)
    ])


def save_evaluation_plots(y_test, y_pred, model_name):
    """ذخیره نمودار مقایسه واقعی با پیش‌بینی و نمودار خطا (Residuals)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # نمودار ۱: Actual vs Predicted (هر دو در یک شکل)
    axes[0].scatter(y_test, y_pred, alpha=0.6, edgecolor="k")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    axes[0].set_title(f"Actual vs Predicted ({model_name})")
    axes[0].set_xlabel("Actual Price (USD)")
    axes[0].set_ylabel("Predicted Price (USD)")

    # نمودار ۲: Residual Plot (توزیع خطاها)
    residuals = y_test - y_pred
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.6, edgecolor="k", ax=axes[1])
    axes[1].axhline(0, color="red", linestyle="--", lw=2)
    axes[1].set_title(f"Residual Plot ({model_name})")
    axes[1].set_xlabel("Predicted Price (USD)")
    axes[1].set_ylabel("Residuals (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig("images/model_evaluation.png", dpi=150)
    plt.close()


def main():
    # ۲. بارگذاری داده و مهندسی ویژگی
    df = pd.read_csv("data/house_prices_practice.csv")
    df = add_features(df)

    X = df.drop("SalePrice_USD", axis=1)
    y = df["SalePrice_USD"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # ۳. تعریف مدل‌ها و فضای جستجوی هایپرپارامترها
    model_configs = {
        "Linear Regression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0, 50.0]}),
        "Lasso": (Lasso(max_iter=5000), {"model__alpha": [10.0, 100.0, 500.0, 1000.0]}),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"model__n_estimators": [100, 200], "model__max_depth": [8, 12, None]}
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]}
        )
    }

    results = []
    best_overall_model = None
    best_overall_name = None
    best_cv_score = -np.inf

    # ۴. آموزش، تیونینگ و مقایسه همه مدل‌ها
    for name, (estimator, params) in model_configs.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        if params:
            search = GridSearchCV(pipe, params, cv=cv, scoring="r2", n_jobs=-1)
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            cv_r2 = search.best_score_
        else:
            cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean()
            pipe.fit(X_train, y_train)
            best_pipe = pipe

        y_pred = best_pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_r2 = r2_score(y_test, y_pred)
        train_r2 = r2_score(y_train, best_pipe.predict(X_train))

        results.append({
            "Model": name,
            "CV_R2": round(cv_r2, 4),
            "Train_R2": round(train_r2, 4),
            "Test_R2": round(test_r2, 4),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2)
        })

        # انتخاب خودکار بهترین مدل بر اساس CV R2
        if cv_r2 > best_cv_score:
            best_cv_score = cv_r2
            best_overall_model = best_pipe
            best_overall_name = name

    results_df = pd.DataFrame(results).sort_values(by="CV_R2", ascending=False)
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    print(f"\nBest Model Selected: {best_overall_name} (CV R2: {best_cv_score:.4f})")

    # ۵. ذخیره بهترین مدل و نمودارهای ارزیابی
    joblib.dump(best_overall_model, "models/best_model.pkl")
    best_preds = best_overall_model.predict(X_test)
    save_evaluation_plots(y_test, best_preds, best_overall_name)
    print("Saved best model to models/best_model.pkl and plot to images/model_evaluation.png")


if __name__ == "__main__":
    main()