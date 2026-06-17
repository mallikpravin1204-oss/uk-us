from pathlib import Path
import pandas as pd
import statsmodels.api as sm

# ==================================================
# Paths
# ==================================================

project_root = Path(__file__).resolve().parent.parent

processed_dir = project_root / "data" / "processed"
tables_dir = project_root / "tables"

tables_dir.mkdir(exist_ok=True)

# ==================================================
# Load Data
# ==================================================

df = pd.read_csv(
    processed_dir / "market_linkage_dataset.csv",
    parse_dates=["Date"]
)

# ==================================================
# TABLE 1
# Summary Statistics
# ==================================================

summary = pd.DataFrame({
    "Mean": [
        df["uk_return"].mean(),
        df["us_return"].mean()
    ],
    "Median": [
        df["uk_return"].median(),
        df["us_return"].median()
    ],
    "Std Dev": [
        df["uk_return"].std(),
        df["us_return"].std()
    ],
    "Min": [
        df["uk_return"].min(),
        df["us_return"].min()
    ],
    "Max": [
        df["uk_return"].max(),
        df["us_return"].max()
    ],
    "Skewness": [
        df["uk_return"].skew(),
        df["us_return"].skew()
    ],
    "Kurtosis": [
        df["uk_return"].kurtosis(),
        df["us_return"].kurtosis()
    ]
},
index=[
    "FTSE100 Return",
    "S&P500 Return"
])

summary = summary.round(4)

summary.to_csv(
    tables_dir / "table1_summary_statistics.csv"
)

# ==================================================
# TABLE 2
# Correlation Matrix
# ==================================================

corr = df[
    [
        "uk_return",
        "us_return",
        "us_return_lag1"
    ]
].corr().round(4)

corr.to_csv(
    tables_dir / "table2_correlation_matrix.csv"
)

# ==================================================
# MODEL 1
# ==================================================

X1 = sm.add_constant(
    df["us_return_lag1"]
)

y = df["uk_return"]

model1 = sm.OLS(
    y,
    X1
).fit()

table3 = pd.DataFrame({
    "Coefficient": model1.params,
    "Std Error": model1.bse,
    "t-stat": model1.tvalues,
    "p-value": model1.pvalues
})

table3 = table3.round(4)

table3.loc["Adj R²"] = [
    model1.rsquared_adj,
    "",
    "",
    ""
]

table3.to_csv(
    tables_dir / "table3_model1_results.csv"
)

# ==================================================
# MODEL 2
# ==================================================

X2 = df[
    [
        "us_return_lag1",
        "COVID",
        "RUWAR"
    ]
]

X2 = sm.add_constant(X2)

model2 = sm.OLS(
    y,
    X2
).fit()

table4 = pd.DataFrame({
    "Coefficient": model2.params,
    "Std Error": model2.bse,
    "t-stat": model2.tvalues,
    "p-value": model2.pvalues
})

table4 = table4.round(4)

table4.loc["Adj R²"] = [
    model2.rsquared_adj,
    "",
    "",
    ""
]

table4.to_csv(
    tables_dir / "table4_model2_results.csv"
)

# ==================================================
# TABLE 5
# Correlation by Period
# ==================================================

pre_covid = df[
    df["Date"] < "2020-03-11"
]

covid = df[
    (df["Date"] >= "2020-03-11")
    &
    (df["Date"] < "2022-02-24")
]

ruwar = df[
    (df["Date"] >= "2022-02-24")
    &
    (df["Date"] <= "2022-12-31")
]

post_ruwar = df[
    df["Date"] > "2022-12-31"
]

table5 = pd.DataFrame({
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
        covid["uk_return"].corr(
            covid["us_return"]
        ),
        ruwar["uk_return"].corr(
            ruwar["us_return"]
        ),
        post_ruwar["uk_return"].corr(
            post_ruwar["us_return"]
        )
    ]
})

table5 = table5.round(4)

table5.to_csv(
    tables_dir / "table5_correlation_by_period.csv",
    index=False
)

# ==================================================
# Display Output
# ==================================================

print("=" * 60)
print("REPORT TABLES GENERATED")
print("=" * 60)

print("\nTable 1")
print(summary)

print("\nTable 2")
print(corr)

print("\nTable 3")
print(table3)

print("\nTable 4")
print(table4)

print("\nTable 5")
print(table5)

print("\nSaved To:")
print(tables_dir)