import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
np.random.seed(42)

dates = pd.date_range(start="2022-01-01", end="2023-12-31", freq="D")
n = len(dates)

# base sales grow slowly over time
trend = 500_000 * (1.0006 ** np.arange(n))

# weekends sell more
day_of_week = np.array([d.weekday() for d in dates])
weekend_boost = np.where(day_of_week >= 4, 1.25, 1.0)

# Q4 is always higher (holiday season)
day_of_year = np.array([d.dayofyear for d in dates])
seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 60) / 365)

# random day-to-day noise
noise = np.random.normal(1.0, 0.08, n)

gmv = trend * weekend_boost * seasonal * noise

df = pd.DataFrame({
    "date":           dates,
    "gmv":            gmv.round(2),
    "orders":         (gmv / np.random.uniform(28, 35, n)).round(0).astype(int),
    "active_sellers": (5000 + np.arange(n) * 1.5 + np.random.normal(0, 200, n)).round(0).astype(int),
})

# known events to inject
events = {
    "2022-06-18": (3.8,  "flash_sale",    "618 Flash Sale"),
    "2022-09-02": (0.15, "outage",        "Payment outage"),
    "2022-11-11": (5.2,  "festival",      "11.11 Singles Day"),
    "2022-12-12": (4.1,  "festival",      "12.12 Campaign"),
    "2023-01-22": (2.9,  "viral",         "Viral product day 1"),
    "2023-01-23": (3.1,  "viral",         "Viral product day 2"),
    "2023-01-24": (2.4,  "viral",         "Viral product day 3"),
    "2023-03-15": (0.02, "pipeline_fail", "Data pipeline failure"),
    "2023-06-18": (4.1,  "flash_sale",    "618 Flash Sale"),
    "2023-11-11": (6.0,  "festival",      "11.11 Singles Day"),
    "2023-11-24": (3.2,  "flash_sale",    "Black Friday"),
    "2023-12-12": (4.5,  "festival",      "12.12 Campaign"),
}

df["event_type"]  = "normal"
df["event_label"] = ""

for date_str, (mult, etype, label) in events.items():
    mask = df["date"] == date_str
    df.loc[mask, "gmv"]         = (df.loc[mask, "gmv"] * mult).round(2)
    df.loc[mask, "orders"]      = (df.loc[mask, "orders"] * mult).round(0).astype(int)
    df.loc[mask, "event_type"]  = etype
    df.loc[mask, "event_label"] = label

df["date"] = pd.to_datetime(df["date"])
df.to_csv("data/tiktok_shop_daily.csv", index=False)
print(f"saved {len(df)} rows to data/tiktok_shop_daily.csv")
