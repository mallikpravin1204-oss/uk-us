from pathlib import Path
import pandas as pd
import statsmodels.api as sm
from scipy import stats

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

print("=" * 60)
print("MODEL 1: UK RETURN vs LAGGED US RETURN")
print("=" * 60)

# ==================================================
# Regression Model (1)
#
# R_UK = α + β * R_US(t-1) + ε
# ==================================================

X = df[["us_return_lag1"]]

X = sm.add_constant(X)

y = df["uk_return"]

model1 = sm.OLS(y, X).fit()

# ==================================================
# Full Regression Output
# ==================================================

print(model1.summary())

# ==================================================
# Extract Coefficients
# ==================================================

beta = model1.params["us_return_lag1"]

se_beta = model1.bse["us_return_lag1"]

t_beta = model1.tvalues["us_return_lag1"]

p_beta = model1.pvalues["us_return_lag1"]

print("\n" + "=" * 60)
print("HYPOTHESIS TEST 1")
print("H0: β = 0")
print("H1: β ≠ 0")
print("=" * 60)

print(f"Beta Estimate      : {beta:.6f}")
print(f"Standard Error     : {se_beta:.6f}")
print(f"t-statistic        : {t_beta:.6f}")
print(f"p-value            : {p_beta:.6f}")

if p_beta < 0.05:
    print("\nDecision: Reject H0")
    print("Conclusion: β is significantly different from 0")
else:
    print("\nDecision: Fail to Reject H0")
    print("Conclusion: β is NOT significantly different from 0")

# ==================================================
# H0 : β = 1
#
# t = (b - 1) / SE(b)
# ==================================================

t_beta_1 = (beta - 1) / se_beta

p_beta_1 = (
    2 *
    (
        1 -
        stats.t.cdf(
            abs(t_beta_1),
            df=model1.df_resid
        )
    )
)

print("\n" + "=" * 60)
print("HYPOTHESIS TEST 2")
print("H0: β = 1")
print("H1: β ≠ 1")
print("=" * 60)

print(f"t-statistic        : {t_beta_1:.6f}")
print(f"p-value            : {p_beta_1:.6f}")

if p_beta_1 < 0.05:
    print("\nDecision: Reject H0")
    print("Conclusion: β is significantly different from 1")
else:
    print("\nDecision: Fail to Reject H0")
    print("Conclusion: β is NOT significantly different from 1")

# ==================================================
# Regression Results Table
# ==================================================

results_table = pd.DataFrame({
    "Coefficient": model1.params,
    "Std_Error": model1.bse,
    "t_stat": model1.tvalues,
    "p_value": model1.pvalues
})

results_table = results_table.round(6)

results_table.to_csv(
    tables_dir / "model1_results.csv"
)

# ==================================================
# Coursework Summary Table
# ==================================================

summary_table = pd.DataFrame({
    "Metric": [
        "Observations",
        "R-squared",
        "Adjusted R-squared",
        "F-statistic",
        "Beta Estimate",
        "Beta Std Error",
        "Beta t-stat",
        "Beta p-value",
        "Test Beta=1 t-stat",
        "Test Beta=1 p-value"
    ],
    "Value": [
        len(df),
        model1.rsquared,
        model1.rsquared_adj,
        model1.fvalue,
        beta,
        se_beta,
        t_beta,
        p_beta,
        t_beta_1,
        p_beta_1
    ]
})

summary_table = summary_table.round(6)

summary_table.to_csv(
    tables_dir / "model1_summary.csv",
    index=False
)

# ==================================================
# Display Key Results
# ==================================================

print("\n" + "=" * 60)
print("KEY RESULTS")
print("=" * 60)

print(f"Observations       : {len(df)}")
print(f"R-Squared          : {model1.rsquared:.4f}")
print(f"Adj R-Squared      : {model1.rsquared_adj:.4f}")
print(f"Beta Estimate      : {beta:.6f}")
print(f"Beta p-value       : {p_beta:.6f}")

print("\nFiles Saved:")
print(f"{tables_dir}/model1_results.csv")
print(f"{tables_dir}/model1_summary.csv")