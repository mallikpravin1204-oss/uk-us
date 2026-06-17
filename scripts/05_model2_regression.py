from pathlib import Path
import pandas as pd
import statsmodels.api as sm

# ==================================================
# Paths
# ==================================================

project_root = Path(__file__).resolve().parent.parent

processed_dir = project_root / "data" / "processed"
tables_dir = project_root / "tables"

# ==================================================
# Load Data
# ==================================================

df = pd.read_csv(
    processed_dir / "market_linkage_dataset.csv"
)

# ==================================================
# Model 2
# ==================================================

X = df[
    [
        "us_return_lag1",
        "COVID",
        "RUWAR"
    ]
]

X = sm.add_constant(X)

y = df["uk_return"]

model2 = sm.OLS(y, X).fit()

print(model2.summary())

# ==================================================
# Save Results
# ==================================================

results = pd.DataFrame({
    "Coefficient": model2.params,
    "Std_Error": model2.bse,
    "t_stat": model2.tvalues,
    "p_value": model2.pvalues
})

results.round(6).to_csv(
    tables_dir / "model2_results.csv"
)

# ==================================================
# Key Tests
# ==================================================

print("\nCOVID")
print(f"Coefficient : {model2.params['COVID']:.6f}")
print(f"p-value     : {model2.pvalues['COVID']:.6f}")

print("\nRUWAR")
print(f"Coefficient : {model2.params['RUWAR']:.6f}")
print(f"p-value     : {model2.pvalues['RUWAR']:.6f}")

print("\nUS Lag Return")
print(f"Coefficient : {model2.params['us_return_lag1']:.6f}")
print(f"p-value     : {model2.pvalues['us_return_lag1']:.6f}")