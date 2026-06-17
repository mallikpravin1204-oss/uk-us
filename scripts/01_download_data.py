from pathlib import Path
import yfinance as yf

start_date = "2010-01-01"
end_date = "2025-12-31"

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data" / "raw"

ftse = yf.download(
    "^FTSE",
    start=start_date,
    end=end_date,
    auto_adjust=False
)

sp500 = yf.download(
    "^GSPC",
    start=start_date,
    end=end_date,
    auto_adjust=False
)

ftse.columns = ftse.columns.get_level_values(0)
sp500.columns = sp500.columns.get_level_values(0)

ftse.to_csv(data_dir / "ftse100.csv")
sp500.to_csv(data_dir / "sp500.csv")