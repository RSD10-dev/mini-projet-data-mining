import pandas as pd
import pytest

from src.data_quality import data_quality_report, duplicate_rows_count


def test_data_quality_report():
    data = pd.DataFrame({
        "Age": [20, 30, None],
        "Occupation": ["Engineer", "Teacher", "Engineer"],
    })

    report = data_quality_report(data)

    assert list(report.columns) == [
        "column", "dtype", "missing_count", "missing_pct", "unique_count"
    ]
    assert report.loc[report.column.eq("Age"), "missing_count"].iloc[0] == 1
    assert report.loc[report.column.eq("Age"), "unique_count"].iloc[0] == 2
    assert report.loc[report.column.eq("Occupation"), "unique_count"].iloc[0] == 2


def test_duplicate_rows_count():
    data = pd.DataFrame({
        "Age": [20, 30, 20],
        "Occupation": ["Engineer", "Teacher", "Engineer"],
    })

    assert duplicate_rows_count(data) == 1


def test_invalid_input():
    with pytest.raises(TypeError):
        data_quality_report([1, 2, 3])
