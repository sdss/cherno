#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: dataframes.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Conversions between data frame libraries.

`cherno` uses polars but some of its dependencies, in particular `coordio`, use pandas.
This is the only module that should import pandas. Data frames must be converted as soon
as they are received and just before they are passed to other packages.

Missing values are always NaN, as in pandas, and not null.
"""

from __future__ import annotations

import pandas
import polars
from astropy.table import Table


__all__ = ["PANDAS_VERSION", "from_pandas", "to_pandas", "to_table", "read_sql"]


#: The major version of pandas.
PANDAS_VERSION = int(pandas.__version__.split(".")[0])


def from_pandas(df: pandas.DataFrame, index: str | None = None) -> polars.DataFrame:
    """Converts a pandas data frame to polars.

    Unlike ``polars.from_pandas`` this does not require ``pyarrow``.

    Parameters
    ----------
    df
        The pandas data frame.
    index
        The name of the column in which to store the index, which will be the first one.
        If `None`, the index is lost.

    """

    data = {}
    if index is not None:
        data[index] = df.index.to_numpy()

    for column in df.columns:
        values = df[column].to_numpy()
        # Strings. Convert to a list to let polars determine the type.
        data[str(column)] = values.tolist() if values.dtype.kind == "O" else values

    return polars.DataFrame(data)


def to_pandas(df: polars.DataFrame) -> pandas.DataFrame:
    """Converts a polars data frame to pandas. The data are copied."""

    return pandas.DataFrame({col.name: col.to_numpy(writable=True) for col in df})


def to_table(df: polars.DataFrame) -> Table:
    """Converts a polars data frame to an astropy table."""

    data = {}
    for col in df:
        values = col.to_numpy()
        # FITS files need strings with a fixed length.
        data[col.name] = values.astype(str) if col.dtype == polars.String else values

    return Table(data)


def read_sql(query: str, connection_string: str) -> polars.DataFrame:
    """Queries a database."""

    return from_pandas(pandas.read_sql(query, connection_string))
