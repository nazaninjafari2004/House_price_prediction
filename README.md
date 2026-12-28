# House Price Prediction 🏠

A Machine Learning regression project that predicts house prices based on property features such as area, number of bedrooms, bathrooms, house age, quality, and location.

## Project Overview

This project implements a complete Machine Learning workflow for house price prediction using Python and Scikit-learn.

The dataset is synthetic and designed for educational and practice purposes.

## Machine Learning Workflow

- Data loading and exploration
- Exploratory Data Analysis (EDA)
- Missing value handling
- Numerical feature scaling
- Categorical feature encoding
- Train-test split
- Model training and comparison
- Overfitting analysis
- 5-Fold Cross Validation
- Random Forest Hyperparameter Tuning
- Model evaluation
- Model saving and loading
- Prediction on new house data

## Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Tuned Random Forest

## Best Model

Linear Regression achieved the best performance on the test dataset.

| Metric   |     Score |
| -------- | --------: |
| R² Score |    0.9653 |
| MAE      | 24,376.40 |
| RMSE     | 29,557.36 |

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Structure

```text
house-price-prediction/
│
├── data/
│   └── house_prices_practice.csv
│
├── house.ipynb
├── house_price_prediction.py
├── house_price_model.pkl
├── house_price_model_final.pkl
├── house_price_predictions.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Python script:

```bash
python house_price_prediction.py
```

Or open `house.ipynb` in VS Code and select **Run All**.

## Model Prediction

The trained model is saved as:

`house_price_model_final.pkl`

It can be loaded using Joblib and used to predict house prices for new input data.

## Disclaimer

This project uses a synthetic dataset. Predictions are for educational purposes only and do not represent real-world housing market prices.

## Author

Machine Learning Student