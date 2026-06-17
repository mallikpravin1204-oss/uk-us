from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# Paths
# ==================================================

project_root = Path(__file__).resolve().parent.parent

processed_dir = project_root / "data" / "processed"
figures_dir = project_root / "figures"
tables_dir = project_root / "tables"

figures_dir.mkdir(exist_ok=True)
tables_dir.mkdir(exist_ok=True)

# ==================================================
# Load Data
# ==================================================

df = pd.read_csv(
    processed_dir / "market_linkage_dataset.csv",
    parse_dates=["Date"]
)

# ==================================================
# Rolling Correlation
# ==================================================

df["rolling_corr_30"] = (
    df["uk_return"]
    .rolling(window=30)
    .corr(df["us_return"])
)

# ==================================================
# Rolling Correlation Statistics
# ==================================================

rolling_stats = (
    df["rolling_corr_30"]
    .describe()
    .round(4)
)

print("=" * 60)
print("30-DAY ROLLING CORRELATION")
print("=" * 60)
print(rolling_stats)

rolling_stats.to_csv(
    tables_dir / "rolling_correlation_statistics.csv"
)

# ==================================================
# Plot Rolling Correlation
# ==================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["rolling_corr_30"],
    linewidth=1,
    label="30-Day Rolling Correlation"
)

# COVID marker

plt.axvline(
    pd.Timestamp("2020-03-11"),
    linestyle="--",
    linewidth=1,
    label="COVID Start"
)

# RUWAR marker

plt.axvline(
    pd.Timestamp("2022-02-24"),
    linestyle="--",
    linewidth=1,
    label="RUWAR Start"
)

plt.title(
    "30-Day Rolling Correlation: FTSE100 vs S&P500 Returns"
)

plt.xlabel("Date")
plt.ylabel("Correlation")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    figures_dir / "rolling_correlation.png",
    dpi=300
)

plt.close()

# ==================================================
# Top Correlation Periods
# ==================================================

top_corr = (
    df[
        ["Date", "rolling_corr_30"]
    ]
    .dropna()
    .sort_values(
        by="rolling_corr_30",
        ascending=False
    )
    .head(10)
)

top_corr.to_csv(
    tables_dir / "top_rolling_correlations.csv",
    index=False
)

print("\nTop 10 Highest Correlations")
print(top_corr)

# ==================================================
# ADDITIONAL ANALYSIS
# Correlation by Market Regime
# ==================================================

pre_covid = df[
    df["Date"] < "2020-03-11"
]

covid_period = df[
    (df["Date"] >= "2020-03-11")
    &
    (df["Date"] < "2022-02-24")
]

ruwar_period = df[
    (df["Date"] >= "2022-02-24")
    &
    (df["Date"] <= "2022-12-31")
]

post_ruwar = df[
    df["Date"] > "2022-12-31"
]

# ==================================================
# Correlations
# ==================================================

period_corr = pd.DataFrame({
    "Period": [
        "Pre-COVID",
        "COVID",
        "RUWAR",
        "Post-RUWAR"
    ],
    "Correlation": [
        pre_covid["uk_return"].corr(
            pre_covid["us_return"]
        ),
        covid_period["uk_return"].corr(
            covid_period["us_return"]
        ),
        ruwar_period["uk_return"].corr(
            ruwar_period["us_return"]
        ),
        post_ruwar["uk_return"].corr(
            post_ruwar["us_return"]
        )
    ]
})

period_corr = period_corr.round(4)

print("\n" + "=" * 60)
print("CORRELATION BY PERIOD")
print("=" * 60)
print(period_corr)

period_corr.to_csv(
    tables_dir / "correlation_by_period.csv",
    index=False
)

# ==================================================
# Bar Chart
# ==================================================

plt.figure(figsize=(8, 5))

plt.bar(
    period_corr["Period"],
    period_corr["Correlation"]
)

plt.title(
    "UK-US Market Correlation Across Different Periods"
)

plt.ylabel("Correlation")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "correlation_by_period.png",
    dpi=300
)

plt.close()

# ==================================================
# Save Complete Dataset
# ==================================================

df.to_csv(
    processed_dir /
    "market_linkage_with_rolling_corr.csv",
    index=False
)

print("\nFiles Saved:")
print("rolling_correlation.png")
print("correlation_by_period.png")
print("correlation_by_period.csv")
print("rolling_correlation_statistics.csv")