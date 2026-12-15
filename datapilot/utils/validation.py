from math import isfinite
from numbers import Real

import polars as pl
import pandas as pd
from typing import Union, Tuple

def ensure_polars(df: Union[pd.DataFrame, pl.DataFrame]) -> Tuple[pl.DataFrame, str]:
    """Silently normalizes input dataframes to Polars using zero-copy Arrow memory

    sharing. Tracks the original data type to prevent user friction.
    """
    if isinstance(df, pl.DataFrame):
        return df, "polars"
    elif isinstance(df, pd.DataFrame):
        # Zero-copy conversion from Pandas to Polars via PyArrow
        return pl.from_pandas(df), "pandas"
    else:
        raise TypeError(
            f"Unsupported data type: {type(df)}. "
            "DataPilot accepts either pandas.DataFrame or polars.DataFrame."
        )


def is_id_column(name: str, rows: int, unique: int, nulls: int) -> bool:
    """Require an explicit ID name as well as complete, unique values."""
    name = name.strip().lower()
    return (
        rows > 10 and unique == rows and nulls == 0
        and (name == "id" or name.endswith(("_id", " id", "-id")))
    )


def validate_choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


def validate_number(name, value, *, fraction=False):
    valid = isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
    if not valid or not (0 <= value <= 1 if fraction else value > 0):
        rule = "between 0 and 1 inclusive" if fraction else "positive and finite"
        raise ValueError(f"{name} must be {rule}, got {value!r}")
