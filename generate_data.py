"""Generate a realistic synthetic house-price dataset (1,000 rows).

Price follows a noisy linear relationship with the features, which makes it
a good fit for demonstrating linear regression.
Run:  python generate_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000

area = rng.normal(1800, 600, n).clip(500, 4500).round()
bedrooms = np.clip(np.round(area / 700 + rng.normal(0, 0.8, n)), 1, 6).astype(int)
bathrooms = np.clip(np.round(bedrooms * 0.7 + rng.normal(0, 0.5, n)), 1, 5).astype(int)
age = rng.integers(0, 60, n)
garage = rng.integers(0, 4, n)
distance = rng.gamma(3, 4, n).clip(0.5, 40).round(1)
school_rating = rng.integers(1, 11, n)

price = (
    35_000
    + 125 * area
    + 8_000 * bedrooms
    + 15_000 * bathrooms
    - 1_100 * age
    + 9_000 * garage
    - 3_500 * distance
    + 6_000 * school_rating
    + rng.normal(0, 25_000, n)
).clip(50_000)

df = pd.DataFrame({
    "area_sqft": area.astype(int),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "garage_spaces": garage,
    "distance_to_city_km": distance,
    "school_rating": school_rating,
    "price": price.round(-2).astype(int),
})
df.to_csv("data/house_prices.csv", index=False)
print(df.describe().T)
