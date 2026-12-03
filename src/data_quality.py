import pandas as pd


def data_quality_report(data: pd.DataFrame) -> pd.DataFrame:
    """Return column-level data quality indicators."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    total = len(data)

    report = pd.DataFrame({
        "column": data.columns,
        "dtype": [str(data[col].dtype) for col in data.columns],
        "missing_count": [int(data[col].isna().sum()) for col in data.columns],
        "missing_pct": [
            float(data[col].isna().mean() * 100) if total else 0.0
            for col in data.columns
        ],
        "unique_count": [int(data[col].nunique(dropna=True)) for col in data.columns],
    })

    return report


def duplicate_rows_count(data: pd.DataFrame) -> int:
    """Return the number of duplicated rows."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    return int(data.duplicated().sum())
