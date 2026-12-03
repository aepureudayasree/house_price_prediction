# 🏠 House Price Prediction (Linear Regression + Streamlit)

An interactive app that trains a scikit-learn `LinearRegression` model on a house-price
dataset, shows its performance, and predicts the price of a new house.

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py         # (optional) regenerates data/house_prices.csv
streamlit run app.py
```

## Features
- **Data Explorer** – preview, statistics, correlation heatmap, feature-vs-price scatter
- **Model Performance** – R², MAE, RMSE, actual-vs-predicted plot, residuals, coefficients
- **Predict Price** – form to enter house details and get an estimate
- Sidebar: upload your own CSV, choose target/features, test split, random seed

## Dataset
`data/house_prices.csv` – 1,000 synthetic houses with: `area_sqft`, `bedrooms`, `bathrooms`,
`age_years`, `garage_spaces`, `distance_to_city_km`, `school_rating`, `price`.

To use a real dataset (e.g. Kaggle's House Prices or Ames Housing), upload a CSV with numeric
columns via the sidebar, then pick the target column.

## Structure
```
house_price_app/
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
└── data/house_prices.csv
```
