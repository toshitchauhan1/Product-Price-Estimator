"""
generate_data.py
-----------------
Generates a synthetic but realistic e-commerce product dataset for the
Product Price Estimator project.

In a real-world project you would replace this with your own scraped /
downloaded dataset (e.g. from Kaggle, Amazon product data, etc). The
generation logic here injects real, learnable relationships between
features and price so the rest of the pipeline (EDA, training,
evaluation) behaves like it would on real data.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 8000

np.random.seed(RANDOM_SEED)

CATEGORIES = {
    # category: (base_price, price_std)
    "Electronics": (180, 90),
    "Mobile Phones": (250, 150),
    "Laptops": (450, 200),
    "Home Appliances": (120, 70),
    "Furniture": (150, 100),
    "Clothing": (30, 20),
    "Footwear": (40, 25),
    "Beauty": (20, 15),
    "Sports": (35, 25),
    "Books": (12, 8),
    "Toys": (18, 12),
    "Groceries": (8, 5),
}

BRANDS_TIER = {
    # brand: tier multiplier (premium brands cost more)
    "GenericCo": 0.75,
    "ValueMart": 0.8,
    "StandardGoods": 1.0,
    "TrustBrand": 1.1,
    "EliteWorks": 1.35,
    "PremiumLux": 1.6,
}

MATERIALS = ["Plastic", "Metal", "Wood", "Fabric", "Leather", "Glass", "Composite"]


def generate_dataset(n=N_SAMPLES) -> pd.DataFrame:
    categories = np.random.choice(list(CATEGORIES.keys()), size=n)
    brands = np.random.choice(list(BRANDS_TIER.keys()), size=n)
    materials = np.random.choice(MATERIALS, size=n)

    rating = np.clip(np.random.normal(4.0, 0.6, n), 1.0, 5.0).round(1)
    num_reviews = np.random.poisson(120, n) + 1
    weight_kg = np.clip(np.random.exponential(1.5, n), 0.05, 25).round(2)
    warranty_months = np.random.choice([0, 6, 12, 24, 36], size=n,
                                        p=[0.15, 0.15, 0.4, 0.2, 0.1])
    discount_pct = np.clip(np.random.exponential(8, n), 0, 70).round(1)
    is_bestseller = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    days_since_launch = np.random.randint(1, 2000, n)
    free_shipping = np.random.choice([0, 1], size=n, p=[0.4, 0.6])

    base_price = np.array([CATEGORIES[c][0] for c in categories])
    price_std = np.array([CATEGORIES[c][1] for c in categories])
    brand_mult = np.array([BRANDS_TIER[b] for b in brands])

    noise = np.random.normal(0, 1, n) * price_std

    price = (
        base_price * brand_mult
        + noise
        + (rating - 3.0) * 12          # higher rating -> higher price
        + np.log1p(num_reviews) * 3     # popular items priced slightly higher
        + weight_kg * 4                 # heavier items cost more (rough proxy)
        + warranty_months * 0.8
        - discount_pct * 1.2            # discount pulls "current" price down
        + is_bestseller * 15
        - days_since_launch * 0.01      # older listings drift cheaper
        + free_shipping * 5
    )

    price = np.clip(price, 3, None).round(2)

    df = pd.DataFrame({
        "category": categories,
        "brand": brands,
        "material": materials,
        "rating": rating,
        "num_reviews": num_reviews,
        "weight_kg": weight_kg,
        "warranty_months": warranty_months,
        "discount_pct": discount_pct,
        "is_bestseller": is_bestseller,
        "days_since_launch": days_since_launch,
        "free_shipping": free_shipping,
        "price": price,
    })

    return df


if __name__ == "__main__":
    import os

    df = generate_dataset()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "products.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df.head())
