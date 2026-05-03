import pandas as pd
import numpy as np


def flag_zscore(values, cutoff=2.5):
    mean = values.mean()
    std  = values.std()
    z    = (values - mean) / std
    return z.abs() > cutoff, z.round(3)


def flag_iqr(values, multiplier=2.0):
    q1  = values.quantile(0.25)
    q3  = values.quantile(0.75)
    iqr = q3 - q1
    too_low  = values < (q1 - multiplier * iqr)
    too_high = values > (q3 + multiplier * iqr)
    return too_low | too_high


def flag_rolling_zscore(values, window=30, cutoff=2.5):
    roll_mean = values.rolling(window=window, min_periods=7).mean()
    roll_std  = values.rolling(window=window, min_periods=7).std()
    z = (values - roll_mean) / roll_std
    return z.abs() > cutoff, z.round(3)


def run_detection(df):
    gmv = df["gmv"]

    zscore_flag,  z_vals    = flag_zscore(gmv)
    iqr_flag                 = flag_iqr(gmv)
    rolling_flag, rolling_z  = flag_rolling_zscore(gmv)

    results = df.copy()
    results["flag_zscore"]  = zscore_flag
    results["flag_iqr"]     = iqr_flag
    results["flag_rolling"] = rolling_flag
    results["z_score"]      = z_vals
    results["rolling_z"]    = rolling_z

    # count how many methods agree
    results["votes"] = (
        results["flag_zscore"].astype(int) +
        results["flag_iqr"].astype(int) +
        results["flag_rolling"].astype(int)
    )

    # need at least 2 methods to agree
    results["is_anomaly"] = results["votes"] >= 2

    # is it a spike or a drop?
    global_mean = gmv.mean()
    results["direction"] = np.where(gmv > global_mean, "spike", "drop")

    # how far off is it from the recent average?
    roll_mean_30 = gmv.rolling(30, min_periods=7).mean()
    results["pct_from_avg"] = ((gmv - roll_mean_30) / roll_mean_30 * 100).round(1)

    return results


def get_flagged(results):
    cols = ["date", "gmv", "direction", "votes", "pct_from_avg", "event_type", "event_label"]
    cols = [c for c in cols if c in results.columns]
    flagged = results[results["is_anomaly"]][cols].copy()
    return flagged.sort_values("date").reset_index(drop=True)


def score_model(results):
    actual_anomaly = results["event_type"] != "normal"
    detected       = results["is_anomaly"]

    tp = (detected & actual_anomaly).sum()
    fp = (detected & ~actual_anomaly).sum()
    fn = (~detected & actual_anomaly).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "true_positives":  int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision":       round(precision, 3),
        "recall":          round(recall, 3),
        "f1":              round(f1, 3),
    }


if __name__ == "__main__":
    df = pd.read_csv("data/tiktok_shop_daily.csv", parse_dates=["date"])
    results = run_detection(df)
    flagged = get_flagged(results)
    scores  = score_model(results)

    print("flagged days:")
    print(flagged.to_string(index=False))
    print("\nmodel scores:")
    for k, v in scores.items():
        print(f"  {k}: {v}")
