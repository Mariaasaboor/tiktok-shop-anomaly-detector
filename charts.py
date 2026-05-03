import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

os.makedirs("outputs", exist_ok=True)


def chart_gmv(results, flagged):
    roll_mean = results["gmv"].rolling(30, min_periods=7).mean()

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(results["date"], results["gmv"] / 1e6,
            color="#1A1A2E", linewidth=0.8, alpha=0.55, label="Daily GMV")

    ax.plot(results["date"], roll_mean / 1e6,
            color="#4A90D9", linewidth=2.0, label="30-day average")

    spikes = flagged[flagged["direction"] == "spike"]
    drops  = flagged[flagged["direction"] == "drop"]

    ax.scatter(spikes["date"], spikes["gmv"] / 1e6,
               color="#E8372A", s=75, zorder=5, edgecolors="white", linewidth=0.8, label="Spike")
    ax.scatter(drops["date"],  drops["gmv"]  / 1e6,
               color="#E67E22", s=75, zorder=5, edgecolors="white", linewidth=0.8, label="Drop")

    # label the biggest ones
    top = flagged.nlargest(6, "pct_from_avg")
    for _, row in top.iterrows():
        label = row.get("event_label", "")
        if not label:
            continue
        y = row["gmv"] / 1e6
        ax.annotate(
            label,
            xy=(row["date"], y),
            xytext=(row["date"], y + 0.5),
            fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.7),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="#CCCCCC", alpha=0.9),
        )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.set_ylabel("GMV (USD)", fontsize=10)
    ax.set_title("TikTok Shop — Daily GMV with Anomaly Flags", fontsize=13, pad=12)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_facecolor("#FAFAFA")

    plt.tight_layout()
    plt.savefig("outputs/chart1_gmv.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved outputs/chart1_gmv.png")


def chart_rolling_z(results):
    z = results["rolling_z"].fillna(0)
    cutoff = 2.5

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.axhspan( cutoff, z.max() + 1, color="#FFECEC", alpha=0.6)
    ax.axhspan(z.min() - 1, -cutoff, color="#FFF3E0", alpha=0.5)
    ax.axhline( cutoff, color="#E8372A", linewidth=1.2, linestyle="--", label=f"+{cutoff}σ")
    ax.axhline(-cutoff, color="#E67E22", linewidth=1.2, linestyle="--", label=f"-{cutoff}σ")
    ax.axhline(0, color="#CCCCCC", linewidth=0.8)

    ax.plot(results["date"], z, color="#2C2C54", linewidth=0.9, alpha=0.85, label="Rolling Z (30d)")

    flagged_pts = results[results["is_anomaly"]]
    ax.scatter(flagged_pts["date"], flagged_pts["rolling_z"],
               color="#E8372A", s=45, zorder=5, edgecolors="white", linewidth=0.7)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Rolling Z-score", fontsize=10)
    ax.set_title("Rolling Z-score (30-day window)", fontsize=12, pad=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_facecolor("#FAFAFA")
    ax.set_ylim(z.min() - 0.3, z.max() + 0.3)

    plt.tight_layout()
    plt.savefig("outputs/chart2_rolling_z.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved outputs/chart2_rolling_z.png")


def chart_by_type(flagged):
    if "event_type" not in flagged.columns or flagged.empty:
        return

    grouped = (
        flagged.groupby("event_type")
        .agg(count=("date","count"), avg_dev=("pct_from_avg","mean"))
        .reset_index()
        .sort_values("avg_dev")
    )

    labels = {
        "flash_sale":    "Flash Sale",
        "outage":        "Payment Outage",
        "festival":      "Shopping Festival",
        "viral":         "Viral Product",
        "pipeline_fail": "Pipeline Failure",
        "normal":        "Normal (false positive)",
    }
    grouped["label"] = grouped["event_type"].map(labels).fillna(grouped["event_type"])

    color_map = {
        "Flash Sale":              "#4A90D9",
        "Shopping Festival":       "#2C2C54",
        "Viral Product":           "#7B68EE",
        "Payment Outage":          "#E8372A",
        "Pipeline Failure":        "#CC6200",
        "Normal (false positive)": "#AAAAAA",
    }
    bar_colors = [color_map.get(l, "#888") for l in grouped["label"]]

    fig, ax = plt.subplots(figsize=(10, max(4, len(grouped) * 0.9)))

    bars = ax.barh(grouped["label"], grouped["avg_dev"],
                   color=bar_colors, edgecolor="white", height=0.6)

    for bar, (_, row) in zip(bars, grouped.iterrows()):
        x = bar.get_width()
        ax.text(x + (3 if x >= 0 else -3), bar.get_y() + bar.get_height() / 2,
                f"{row['avg_dev']:+.0f}%  (n={int(row['count'])})",
                va="center", ha="left" if x >= 0 else "right", fontsize=9)

    ax.axvline(0, color="#AAAAAA", linewidth=0.8)
    ax.set_xlabel("Avg % change from 30-day average", fontsize=10)
    ax.set_title("Anomaly breakdown by event type", fontsize=12, pad=10)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", left=False)
    ax.grid(axis="x", linestyle="--", linewidth=0.4, alpha=0.4)
    ax.set_facecolor("#FAFAFA")

    plt.tight_layout()
    plt.savefig("outputs/chart3_by_type.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved outputs/chart3_by_type.png")


def make_all_charts(results, flagged):
    print("making charts...")
    chart_gmv(results, flagged)
    chart_rolling_z(results)
    chart_by_type(flagged)
