"""
predict.py
----------
Load the trained pipeline and predict the price of a single product.

Usage:
    python src/predict.py --category Electronics --brand TrustBrand \
        --material Plastic --rating 4.3 --num_reviews 150 --weight_kg 1.2 \
        --warranty_months 12 --discount_pct 10 --is_bestseller 0 \
        --days_since_launch 200 --free_shipping 1

Or import predict_price() directly from Python code (see app/app.py for
an example of this used inside a Flask API).
"""

import argparse
import os

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "price_model.joblib")

_model = None


def load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. Run `python src/train.py` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_price(product: dict) -> float:
    """
    product: dict with keys -
        category, brand, material (strings)
        rating, num_reviews, weight_kg, warranty_months,
        discount_pct, is_bestseller, days_since_launch, free_shipping (numbers)
    """
    model = load_model()
    df = pd.DataFrame([product])
    pred = model.predict(df)[0]
    return round(float(pred), 2)


def parse_args():
    p = argparse.ArgumentParser(description="Predict product price")
    p.add_argument("--category", required=True)
    p.add_argument("--brand", required=True)
    p.add_argument("--material", required=True)
    p.add_argument("--rating", type=float, required=True)
    p.add_argument("--num_reviews", type=int, required=True)
    p.add_argument("--weight_kg", type=float, required=True)
    p.add_argument("--warranty_months", type=int, required=True)
    p.add_argument("--discount_pct", type=float, required=True)
    p.add_argument("--is_bestseller", type=int, choices=[0, 1], required=True)
    p.add_argument("--days_since_launch", type=int, required=True)
    p.add_argument("--free_shipping", type=int, choices=[0, 1], required=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    product = vars(args)
    price = predict_price(product)
    print(f"Estimated price: ${price}")
