"""
eda.py
------
Lightweight exploratory data analysis for the product price dataset.
Run as a script (no Jupyter required) — it saves summary stats and a
few plots into notebooks/eda_outputs/.

    python notebooks/eda.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "products.csv")
OUT_DIR = os.path.join(BASE_DIR, "notebooks", "eda_outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDescribe:\n", df.describe())

    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(f"Shape: {df.shape}\n\n")
        f.write("Missing values:\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n\nDescribe:\n")
        f.write(df.describe().to_string())
        f.write("\n\nCorrelation with price (numeric features):\n")
        f.write(df.corr(numeric_only=True)["price"].sort_values(ascending=False).to_string())

    # Price distribution
    plt.figure(figsize=(7, 4))
    df["price"].hist(bins=50)
    plt.title("Price Distribution")
    plt.xlabel("Price ($)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "price_distribution.png"))
    plt.close()

    # Avg price by category
    plt.figure(figsize=(8, 5))
    df.groupby("category")["price"].mean().sort_values().plot(kind="barh")
    plt.title("Average Price by Category")
    plt.xlabel("Avg Price ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "avg_price_by_category.png"))
    plt.close()

    # Rating vs price
    plt.figure(figsize=(6, 5))
    plt.scatter(df["rating"], df["price"], alpha=0.15, s=10)
    plt.title("Rating vs Price")
    plt.xlabel("Rating")
    plt.ylabel("Price ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rating_vs_price.png"))
    plt.close()

    print(f"\nSaved EDA outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
