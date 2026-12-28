import pandas as pd


def unique_name(name: str, taken) -> str:
    """Return name, or name_1, name_2, ... if it is already taken."""
    if name not in taken:
        return name
    number = 1
    while f"{name}_{number}" in taken:
        number += 1
    return f"{name}_{number}"


def pad_to_frame(columns: dict) -> pd.DataFrame:
    """
    Build a DataFrame from 1-D arrays that may have different lengths.

    Shorter columns are padded with NaN at the end. Rows are matched by sample
    number, not by time.
    """
    return pd.DataFrame({name: pd.Series(values) for name, values in columns.items()})
