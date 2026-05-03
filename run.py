import os
import pandas as pd

import generate_data   # creates the CSV
from detect import run_detection, get_flagged, score_model
from charts import make_all_charts

os.makedirs("data",    exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 1. load data
df = pd.read_csv("data/tiktok_shop_daily.csv", parse_dates=["date"])
print(f"loaded {len(df)} days of data\n")

# 2. run detection
results = run_detection(df)
flagged = get_flagged(results)

print(f"anomalies found: {len(flagged)}")
print(flagged[["date","gmv","direction","pct_from_avg","event_label"]].to_string(index=False))

# 3. score the model
scores = score_model(results)
print(f"\nmodel performance:")
print(f"  precision : {scores['precision']}")
print(f"  recall    : {scores['recall']}")
print(f"  f1 score  : {scores['f1']}")

# 4. save results to csv
flagged.to_csv("outputs/flagged_days.csv", index=False)
print("\nsaved outputs/flagged_days.csv")

# 5. make charts
make_all_charts(results, flagged)

print("\ndone.")
