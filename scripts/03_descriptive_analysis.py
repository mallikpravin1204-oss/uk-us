from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
# Summary Statistics
# ==================================================

summary = df[
    ["uk_return", "us_return"]
].describe().T

summary["skew"] = df[
    ["uk_return", "us_return"]
].skew()

summary["kurtosis"] = df[
    ["uk_return", "us_return"]
].kurtosis()

summary = summary.round(4)

summary.to_csv(
    tables_dir / "summary_statistics.csv"
)

print(summary)

# ==================================================
# Correlation Matrix
# ==================================================

corr = df[
    ["uk_return",
     "us_return",
     "us_return_lag1"]
].corr()

corr.to_csv(
    tables_dir / "correlation_matrix.csv"
)

print("\nCorrelation Matrix")
print(corr.round(4))

# ==================================================
# UK Returns Time Series
# ==================================================

plt.figure(figsize=(12,6))

plt.plot(
    df["Date"],
    df["uk_return"]
)

plt.title("FTSE100 Daily Returns")
plt.xlabel("Date")
plt.ylabel("Return")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "uk_returns_timeseries.png"
)

plt.close()

# ==================================================
# US Returns Time Series
# ==================================================

plt.figure(figsize=(12,6))

plt.plot(
    df["Date"],
    df["us_return"]
)

plt.title("S&P500 Daily Returns")
plt.xlabel("Date")
plt.ylabel("Return")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "us_returns_timeseries.png"
)

plt.close()

# ==================================================
# Histogram UK
# ==================================================

plt.figure(figsize=(8,5))

sns.histplot(
    df["uk_return"],
    bins=50,
    kde=True
)

plt.title("Distribution of FTSE100 Returns")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "uk_histogram.png"
)

plt.close()

# ==================================================
# Histogram US
# ==================================================

plt.figure(figsize=(8,5))

sns.histplot(
    df["us_return"],
    bins=50,
    kde=True
)

plt.title("Distribution of S&P500 Returns")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "us_histogram.png"
)

plt.close()

# ==================================================
# Scatter Plot
# ==================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x="us_return_lag1",
    y="uk_return",
    data=df,
    alpha=0.4
)

plt.title(
    "UK Returns vs Lagged US Returns"
)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "scatter_plot.png"
)

plt.close()

print("\nAnalysis Completed")