import pandas as pd
import pytest

from src.data.loader import load_pjme_csv


def test_load_pjme_csv_reads_datetime_column(tmp_path):
    path = tmp_path / "PJME_hourly.csv"
    path.write_text(
        "Datetime,PJME_MW\n"
        "2018-01-01 00:00:00,31000\n"
        "2018-01-01 01:00:00,30500\n",
        encoding="utf-8",
    )
    df = load_pjme_csv(path)
    assert list(df.columns) == ["load"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.loc["2018-01-01 00:00", "load"] == 31000.0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pjme_csv(tmp_path / "not_exist.csv")
