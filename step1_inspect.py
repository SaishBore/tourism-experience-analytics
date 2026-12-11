"""Step 1: load every dataset file and look at what is inside (changes nothing)."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")  # put the downloaded files in this folder


def load_all(folder: Path) -> dict:
    """Read all CSV and Excel files into a dictionary of DataFrames."""
    tables = {}
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".csv":
            try:
                tables[path.stem] = pd.read_csv(path)
            except UnicodeDecodeError:
                tables[path.stem] = pd.read_csv(path, encoding="latin-1")
        elif suffix in (".xlsx", ".xls"):
            tables[path.stem] = pd.read_excel(path)
    return tables


def inspect(name: str, df: pd.DataFrame) -> None:
    """Print size, column types, missing values, duplicates and sample rows."""
    print(f"\n{'=' * 60}\n{name}: {df.shape[0]} rows, {df.shape[1]} columns")
    summary = pd.DataFrame(
        {"type": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()}
    )
    print(summary.to_string())
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    tables = load_all(DATA_DIR)
    if not tables:
        print(f"No CSV or Excel files found in '{DATA_DIR.resolve()}'")
    for name, df in tables.items():
        inspect(name, df)