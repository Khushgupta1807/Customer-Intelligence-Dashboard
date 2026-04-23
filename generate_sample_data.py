"""
generate_sample_data.py — Create a realistic synthetic Olist-style dataset.

Run once:  python generate_sample_data.py
Produces:  olist_orders.csv  (~10 000 rows)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 10_000

CATEGORIES = [
    "bed_bath_table", "health_beauty", "sports_leisure",
    "furniture_decor", "computers_accessories", "housewares",
    "watches_gifts", "telephony", "garden_tools", "auto",
    "cool_stuff", "perfumery", "toys", "baby", "fashion_bags_accessories",
]

# Dates spread over ~18 months
start = pd.Timestamp("2017-01-01")
end = pd.Timestamp("2018-06-30")
timestamps = pd.to_datetime(
    np.random.randint(start.value // 10**9, end.value // 10**9, size=N),
    unit="s",
)

delivery_days = np.random.lognormal(mean=2.3, sigma=0.5, size=N).clip(1, 60).astype(int)
price = np.random.lognormal(mean=4.0, sigma=0.8, size=N).round(2)
freight_value = (price * np.random.uniform(0.05, 0.35, size=N)).round(2)
categories = np.random.choice(CATEGORIES, size=N)

# is_1star probability rises with delivery_days and drops with price
logit = -2.5 + 0.06 * delivery_days - 0.003 * price + 0.01 * freight_value
prob = 1 / (1 + np.exp(-logit))
is_1star = (np.random.random(size=N) < prob).astype(int)

df = pd.DataFrame({
    "order_id": [f"ORD-{i:06d}" for i in range(N)],
    "order_purchase_timestamp": timestamps,
    "delivery_days": delivery_days,
    "price": price,
    "freight_value": freight_value,
    "product_category_name": categories,
    "is_1star": is_1star,
})

df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
df.to_csv("olist_orders.csv", index=False)
print(f"✅ Generated olist_orders.csv  ({len(df):,} rows, {df['is_1star'].mean():.2%} churn rate)")
