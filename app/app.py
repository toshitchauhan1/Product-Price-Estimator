"""
app.py
------
Simple Flask app that serves the trained price-estimation model:
  - GET  /              -> HTML form to try predictions in a browser
  - POST /predict       -> JSON API endpoint

Run with:
    python app/app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys

from flask import Flask, jsonify, render_template, request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import predict_price, load_model  # noqa: E402

app = Flask(__name__)

CATEGORIES = [
    "Electronics", "Mobile Phones", "Laptops", "Home Appliances",
    "Furniture", "Clothing", "Footwear", "Beauty", "Sports", "Books",
    "Toys", "Groceries",
]
BRANDS = ["GenericCo", "ValueMart", "StandardGoods", "TrustBrand", "EliteWorks", "PremiumLux"]
MATERIALS = ["Plastic", "Metal", "Wood", "Fabric", "Leather", "Glass", "Composite"]


@app.route("/")
def index():
    return render_template(
        "index.html", categories=CATEGORIES, brands=BRANDS, materials=MATERIALS
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        product = {
            "category": data["category"],
            "brand": data["brand"],
            "material": data["material"],
            "rating": float(data["rating"]),
            "num_reviews": int(data["num_reviews"]),
            "weight_kg": float(data["weight_kg"]),
            "warranty_months": int(data["warranty_months"]),
            "discount_pct": float(data["discount_pct"]),
            "is_bestseller": int(data["is_bestseller"]),
            "days_since_launch": int(data["days_since_launch"]),
            "free_shipping": int(data["free_shipping"]),
        }
        price = predict_price(product)
        return jsonify({"success": True, "estimated_price": price})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    load_model()  # fail fast if model isn't trained yet
    app.run(debug=True, port=5000)
