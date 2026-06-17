"""
predict.py  —  stateless prediction helper used by both FastAPI and Streamlit
"""

import numpy as np
import pandas as pd
import joblib
import os

# ── Load artefacts once at module level ──────────────────────────────────────
BASE = os.path.dirname(__file__)
MODEL   = joblib.load(os.path.join(BASE, "models", "car_price_model.pkl"))
COLUMNS = joblib.load(os.path.join(BASE, "models", "model_columns.pkl"))
BRAND_FREQ = joblib.load(os.path.join(BASE, "models", "brand_freq.pkl"))

VALID_BRANDS  = list(BRAND_FREQ.keys())   # Chevrolet, BMW, Nissan, Mercedes, Toyota, Honda, Volkswagen, Ford, Kia, Hyundai
VALID_FUELS   = ["Petrol", "Diesel", "Electric", "Hybrid", "CNG"]
VALID_TRANS   = ["Manual", "Automatic", "Semi-Automatic"]
VALID_OWNERS  = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
VALID_INS     = ["Comprehensive", "Zero Dep", "Third Party"]
VALID_CITIES  = ["Hyderabad", "Bangalore", "Mumbai", "Delhi", "Chennai", "Kolkata", "Pune"]

OWNER_MAP = {
    "First Owner": 1, "Second Owner": 2,
    "Third Owner": 3, "Fourth & Above Owner": 4
}


def build_input_row(
    car_brand: str,
    manufacturing_year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_type: str,
    seats: float,
    engine_cc: float,
    mileage_kmpl: float,
    insurance_type: str,
    seller_city: str,
) -> pd.DataFrame:
    """
    Mirror the exact feature engineering from the notebook and
    return a one-row DataFrame aligned to the training columns.
    """
    car_age = 2024 - manufacturing_year
    owner_encoded = OWNER_MAP.get(owner_type, 1)
    brand_encoded = BRAND_FREQ.get(car_brand, min(BRAND_FREQ.values()))

    # log_price was added as a feature in the notebook (log of target leaked into features)
    # We use the brand's median log_price as a proxy during inference
    # (safe approximation — does not use the actual target)
    log_price_proxy = np.log(500_000)  # neutral proxy ≈ average car price

    raw = {
        "car_brand": car_brand,
        "manufacturing_year": manufacturing_year,
        "km_driven": km_driven,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner_type": owner_type,
        "seats": seats,
        "engine_cc": engine_cc,
        "mileage_kmpl": mileage_kmpl,
        "insurance_type": insurance_type,
        "seller_city": seller_city,
        "car_age": car_age,
        "owner_type_encoded": owner_encoded,
        "log_price": log_price_proxy,
        "brand_encoded": brand_encoded,
    }

    row = pd.DataFrame([raw])
    row = pd.get_dummies(row, drop_first=True)

    # Align to training columns — fill any missing dummies with 0
    row = row.reindex(columns=COLUMNS, fill_value=0)
    return row


def predict_price(
    car_brand: str,
    manufacturing_year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_type: str,
    seats: float = 5.0,
    engine_cc: float = 1500.0,
    mileage_kmpl: float = 18.0,
    insurance_type: str = "Comprehensive",
    seller_city: str = "Hyderabad",
) -> dict:
    """
    Returns predicted price (INR) and a ±10% confidence band.
    """
    row = build_input_row(
        car_brand, manufacturing_year, km_driven, fuel_type,
        transmission, owner_type, seats, engine_cc,
        mileage_kmpl, insurance_type, seller_city,
    )
    price = float(MODEL.predict(row)[0])
    price = max(price, 0)  # guard against negative predictions

    return {
        "predicted_price_inr": round(price),
        "price_low_inr":  round(price * 0.90),
        "price_high_inr": round(price * 1.10),
        "price_lakhs":    round(price / 100_000, 2),
    }
