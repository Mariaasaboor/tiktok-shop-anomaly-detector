# TikTok Shop — Sales Anomaly Detector

Detects unusual days in TikTok Shop GMV data using three statistical methods.
Flags spikes (flash sales, viral products) and drops (outages, pipeline failures) for analyst review.

---

## Results

| Metric | Value |
|--------|-------|
| Precision | 1.00 |
| Recall | 0.83 |
| F1 Score | 0.91 |
| Days analysed | 730 |
| Anomalies detected | 10 |
| False positives | 0 |

---

## Charts

![GMV with anomaly flags](outputs/chart1_gmv.png)

![Rolling Z-score](outputs/chart2_rolling_z.png)

![Breakdown by type](outputs/chart3_by_type.png)

---

## How it works

Three methods run on every day. A day is flagged if at least 2 methods agree.

**Z-score** — flags days where `|z| > 2.5` compared to the overall dataset mean.

**IQR** — flags days outside `[Q1 − 2×IQR, Q3 + 2×IQR]`. Handles skewed distributions better than Z-score.

**Rolling Z-score** — flags days where `|z| > 2.5` compared to the last 30 days only. Most useful on trending data because it adapts to growth and doesn't flag normal high-sales periods as anomalies.

---

## Dataset

Synthetic daily GMV data for 2022–2023. Generated with realistic e-commerce patterns:
- Growth trend (~25% annual)
- Weekend uplift (~25% higher Fri–Sun)
- Seasonal variation (Q4 peak)
- 12 labelled events used for model evaluation

No public TikTok Shop GMV data exists at this granularity, so the dataset was generated to match known e-commerce patterns.

---

## Usage

```bash
pip install -r requirements.txt
python run.py
```

Outputs:
```
data/tiktok_shop_daily.csv
outputs/flagged_days.csv
outputs/chart1_gmv.png
outputs/chart2_rolling_z.png
outputs/chart3_by_type.png
```

---

## Files

```
├── generate_data.py   # builds the dataset
├── detect.py          # detection logic + model scoring
├── charts.py          # chart generation
├── run.py             # runs everything
├── requirements.txt
└── README.md
```

---

## Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
scipy>=1.10
```

---

## Detected anomalies

| Date | GMV | Direction | % from avg | Event |
|------|-----|-----------|------------|-------|
| 2022-06-18 | $3.31M | spike | +275% | 618 Flash Sale |
| 2022-09-02 | $0.14M | drop  | −83%  | Payment outage |
| 2022-11-11 | $3.10M | spike | +428% | 11.11 Singles Day |
| 2023-01-22 | $1.92M | spike | +229% | Viral product day 1 |
| 2023-03-15 | $0.01M | drop  | −98%  | Data pipeline failure |
| 2023-06-18 | $4.10M | spike | +288% | 618 Flash Sale |
| 2023-11-11 | $4.44M | spike | +493% | 11.11 Singles Day |
| 2023-11-24 | $1.94M | spike | +155% | Black Friday |
| 2023-12-12 | $2.48M | spike | +258% | 12.12 Campaign |

---

## Possible next steps

- Connect to a live data source instead of CSV
- Add email/Slack alert when anomaly is detected
- Try ARIMA or Prophet for forecast-based bounds instead of rolling Z-score
- Extend to orders and active seller metrics, not just GMV
