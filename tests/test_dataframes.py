#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_dataframes.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib

import numpy
import pandas
import polars
import pytest
from astropy.io import fits

import cherno
from cherno.dataframes import from_pandas, read_sql, to_pandas, to_table


@pytest.fixture()
def df():
    return pandas.DataFrame(
        {
            "site": ["APO", "LCO", "APO"],
            "value": [1.5, numpy.nan, -2.0],
            "number": [3, 2, 1],
            "flag": numpy.array([0, 1, 2], dtype="int16"),
        },
        index=[7, 3, 5],
    )


def test_from_pandas(df: pandas.DataFrame):
    result = from_pandas(df)

    assert result.schema == {
        "site": polars.String,
        "value": polars.Float64,
        "number": polars.Int64,
        "flag": polars.Int16,
    }
    assert result["site"].to_list() == ["APO", "LCO", "APO"]

    # Missing values are NaN, not null.
    assert result["value"].null_count() == 0
    assert result["value"].is_nan().to_list() == [False, True, False]


def test_from_pandas_index(df: pandas.DataFrame):
    result = from_pandas(df, index="id")

    assert result.columns == ["id", *df.columns]
    assert result["id"].to_list() == [7, 3, 5]


def test_to_pandas(df: pandas.DataFrame):
    original = from_pandas(df)
    result = to_pandas(original)

    assert result.index.tolist() == [0, 1, 2]
    assert result.columns.tolist() == df.columns.tolist()
    assert result.dtypes[["value", "number", "flag"]].tolist() == [
        "float64",
        "int64",
        "int16",
    ]
    numpy.testing.assert_array_equal(result["value"], df["value"])

    # coordio modifies the data frames that it receives.
    result.loc[0, "value"] = 100
    assert original["value"][0] == 1.5


def test_to_table(df: pandas.DataFrame, tmp_path: pathlib.Path):
    path = tmp_path / "table.fits"
    fits.BinTableHDU(to_table(from_pandas(df)).as_array()).writeto(path)

    with fits.open(path) as hdul:
        columns = {column.name: column.format for column in hdul[1].columns}
        assert columns == {"site": "3A", "value": "D", "number": "K", "flag": "I"}
        assert hdul[1].data["site"].tolist() == ["APO", "LCO", "APO"]
        numpy.testing.assert_array_equal(hdul[1].data["value"], df["value"])


def test_read_sql(df: pandas.DataFrame, mocker):
    mock = mocker.patch.object(pandas, "read_sql", return_value=df)

    assert read_sql("SELECT 1", "postgresql://db")["number"].to_list() == [3, 2, 1]
    mock.assert_called_once_with("SELECT 1", "postgresql://db")


def test_only_module_with_pandas():
    """The rest of the code does not use pandas."""

    root = pathlib.Path(cherno.__file__).parent
    files = [path for path in root.rglob("*.py") if "import pandas" in path.read_text()]

    assert [path.name for path in files] == ["dataframes.py"]
