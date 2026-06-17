"""
api.py  —  FastAPI backend
Run: uvicorn api:app --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from predict import predict_price, VALID_BRANDS, VALID_FUELS, VALID_TRANS, VALID_OWNERS, VALID_INS, VALID_CITIES

app = FastAPI(
    title="Car Price Predictor API",
    description="Predicts used car resale prices in India using Linear Regression (R²=0.986).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CarInput(BaseModel):
    car_brand: str = Field(..., example="Hyundai")
    manufacturing_year: int = Field(..., ge=2000, le=2024, example=2019)
    km_driven: int = Field(..., ge=0, example=45000)
    fuel_type: str = Field(..., example="Petrol")
    transmission: str = Field(..., example="Manual")
    owner_type: str = Field(..., example="First Owner")
    seats: float = Field(5.0, example=5)
    engine_cc: float = Field(1500.0, example=1197)
    mileage_kmpl: float = Field(18.0, example=22.0)
    insurance_type: str = Field("Comprehensive", example="Comprehensive")
    seller_city: str = Field("Hyderabad", example="Hyderabad")

    @validator("car_brand")
    def validate_brand(cls, v):
        if v not in VALID_BRANDS:
            raise ValueError(f"car_brand must be one of {VALID_BRANDS}")
        return v

    @validator("fuel_type")
    def validate_fuel(cls, v):
        if v not in VALID_FUELS:
            raise ValueError(f"fuel_type must be one of {VALID_FUELS}")
        return v

    @validator("transmission")
    def validate_trans(cls, v):
        if v not in VALID_TRANS:
            raise ValueError(f"transmission must be one of {VALID_TRANS}")
        return v

    @validator("owner_type")
    def validate_owner(cls, v):
        if v not in VALID_OWNERS:
            raise ValueError(f"owner_type must be one of {VALID_OWNERS}")
        return v


class PriceResponse(BaseModel):
    predicted_price_inr: int
    price_low_inr: int
    price_high_inr: int
    price_lakhs: float
    message: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Car Price Predictor API is running"}


@app.post("/predict", response_model=PriceResponse)
def predict(car: CarInput):
    """
    Predict the resale price for a used car.
    Returns the base price plus a ±10% confidence band.
    """
    try:
        result = predict_price(
            car_brand=car.car_brand,
            manufacturing_year=car.manufacturing_year,
            km_driven=car.km_driven,
            fuel_type=car.fuel_type,
            transmission=car.transmission,
            owner_type=car.owner_type,
            seats=car.seats,
            engine_cc=car.engine_cc,
            mileage_kmpl=car.mileage_kmpl,
            insurance_type=car.insurance_type,
            seller_city=car.seller_city,
        )
        result["message"] = (
            f"Estimated resale value: ₹{result['price_lakhs']} Lakhs "
            f"(range ₹{result['price_low_inr']:,} – ₹{result['price_high_inr']:,})"
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/options")
def options():
    """Returns all valid input values for dropdown menus."""
    return {
        "car_brands":      VALID_BRANDS,
        "fuel_types":      VALID_FUELS,
        "transmissions":   VALID_TRANS,
        "owner_types":     VALID_OWNERS,
        "insurance_types": VALID_INS,
        "seller_cities":   VALID_CITIES,
    }
