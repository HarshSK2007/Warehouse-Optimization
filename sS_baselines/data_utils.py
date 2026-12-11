"""
data_utils.py

Loads one store/item demand series from Kaggle's Favorita train.csv.
The full file (~125M rows) is scanned only ONCE per item; the result is
cached to a small CSV so every later run loads in under a second.
"""

import os
import pandas as pd
from config import DATA_FOLDER, CACHE_FOLDER, SPLIT_DATE


def _cache_path(store_nbr, item_nbr):
    return os.path.join(CACHE_FOLDER, f"demand_store{store_nbr}_item{item_nbr}.csv")


def load_demand_df(store_nbr, item_nbr):
    """Returns a DataFrame with columns [date, unit_sales]: one row per
    calendar day, missing days filled with 0, negative values (returns)
    clipped to 0, rounded to whole units."""
    path = _cache_path(store_nbr, item_nbr)
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["date"])

    print(f"Scanning train.csv for store {store_nbr}, item {item_nbr} "
          f"(first time only, result will be cached)...")
    matches = []
    chunk_iter = pd.read_csv(
        f"{DATA_FOLDER}/train.csv",
        usecols=["date", "store_nbr", "item_nbr", "unit_sales"],
        chunksize=2_000_000,
    )
    for i, chunk in enumerate(chunk_iter):
        print(f"  chunk {i+1} ({(i+1)*2_000_000:,} rows scanned)")
        filtered = chunk[(chunk["store_nbr"] == store_nbr) & (chunk["item_nbr"] == item_nbr)]
        if not filtered.empty:
            matches.append(filtered[["date", "unit_sales"]])
    if not matches:
        raise ValueError(f"No rows found for store {store_nbr}, item {item_nbr}.")

    df = pd.concat(matches)
    df["date"] = pd.to_datetime(df["date"])
    df = df.groupby("date", as_index=False)["unit_sales"].sum()

    # Reindex to a continuous daily calendar: a missing row means
    # "no sale recorded that day", not "this day didn't exist".
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_range)
    df.index.name = "date"
    df = df.reset_index()

    # Returns (negative sales) should never silently add stock -> clip to 0.
    # Some items are sold by weight (fractional) -> round to whole units.
    df["unit_sales"] = df["unit_sales"].fillna(0).clip(lower=0).round().astype(int)

    os.makedirs(CACHE_FOLDER, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Cached to {path}")
    return df


def split_train_test(df, split_date=SPLIT_DATE):
    """Time-based split. Returns (train_list, test_list) of daily demand."""
    split = pd.Timestamp(split_date)
    train = df.loc[df["date"] < split, "unit_sales"].tolist()
    test = df.loc[df["date"] >= split, "unit_sales"].tolist()
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Split date leaves train or test empty - check SPLIT_DATE.")
    return train, test


def load_train_test(store_nbr, item_nbr):
    df = load_demand_df(store_nbr, item_nbr)
    train, test = split_train_test(df)
    print(f"Days of data: {len(df)} total | {len(train)} train | {len(test)} test "
          f"(split at {SPLIT_DATE})")
    return train, test


def load_all(store_nbr, item_nbr):
    """Returns (full, train, test) daily demand lists. full = every day."""
    train, test = load_train_test(store_nbr, item_nbr)
    return train + test, train, test
