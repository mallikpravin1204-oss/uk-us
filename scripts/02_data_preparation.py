from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# Paths
# ==================================================

project_root = Path(__file__).resolve().parent.parent

raw_dir = project_root / "data" / "raw"
processed_dir = project_root / "data" / "processed"

processed_dir.mkdir(parents=True, exist_ok=True)

# ==================================================
# Load Data
# ==================================================

ftse = pd.read_csv(
    raw_dir / "ftse100.csv",
    parse_dates=["Date"]
)

sp500 = pd.read_csv(
    raw_dir / "sp500.csv",
    parse_dates=["Date"]
)

print("=" * 50)
print("DATA LOADED")
print("=" * 50)

print(f"FTSE Shape: {ftse.shape}")
print(f"SP500 Shape: {sp500.shape}")

# ==================================================
# Calculate Returns
# Rt = (Pt / Pt-1) - 1
# ==================================================

ftse["uk_return"] = (
    ftse["Adj Close"] /
    ftse["Adj Close"].shift(1)
) - 1

sp500["us_return"] = (
    sp500["Adj Close"] /
    sp500["Adj Close"].shift(1)
) - 1

# ==================================================
# Keep Required Columns
# ==================================================

ftse = ftse[
    ["Date", "uk_return"]
]

sp500 = sp500[
    ["Date", "us_return"]
]

# ==================================================
# Merge UK and US Data
# ==================================================

data = pd.merge(
    ftse,
    sp500,
    on="Date",
    how="inner"
)

# ==================================================
# Create Lagged US Return
# R_US(t-1)
# ==================================================

data["us_return_lag1"] = (
    data["us_return"].shift(1)
)

# ==================================================
# Create COVID Dummy
# 0 = Before COVID
# 1 = COVID Period
# ==================================================

covid_start = "2020-03-11"

data["COVID"] = np.where(
    data["Date"] >= covid_start,
    1,
    0
)

# ==================================================
# Create RUWAR Dummy
# 24-Feb-2022 to 31-Dec-2022
# ==================================================

ruwar_start = "2022-02-24"
ruwar_end = "2022-12-31"

data["RUWAR"] = np.where(
    (
        (data["Date"] >= ruwar_start)
        &
        (data["Date"] <= ruwar_end)
    ),
    1,
    0
)

# ==================================================
# Remove Missing Values
# ==================================================

data = data.dropna()

# ==================================================
# Validation Checks
# ==================================================

print("\n" + "=" * 50)
print("DATA VALIDATION")
print("=" * 50)

print(f"Final Dataset Shape: {data.shape}")

print("\nMissing Values:")
print(data.isna().sum())

print("\nColumn Names:")
print(data.columns.tolist())

print("\nFirst 5 Rows:")
print(data.head())

print("\nLast 5 Rows:")
print(data.tail())

# ==================================================
# Save Processed Dataset
# ==================================================

output_file = (
    processed_dir /
    "market_linkage_dataset.csv"
)

data.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 50)
print("DATASET SAVED")
print("=" * 50)
print(f"Location: {output_file}")