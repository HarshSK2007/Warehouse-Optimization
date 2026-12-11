import argparse
import pandas as pd


def prepare_sku_series(csv_path: str, store_nbr: int, item_nbr: int,
                       out_path: str = "sku_demand.csv") -> pd.DataFrame:

    usecols = ["date", "store_nbr", "item_nbr", "unit_sales"]

    dtypes = {
        "store_nbr": "int32",
        "item_nbr": "int64",
        "unit_sales": "float32"
    }

    chunks = []

    for chunk in pd.read_csv(
        csv_path,
        usecols=usecols,
        dtype=dtypes,
        parse_dates=["date"],
        chunksize=2_000_000
    ):
        sub = chunk[
            (chunk["store_nbr"] == store_nbr) &
            (chunk["item_nbr"] == item_nbr)
        ]

        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        raise ValueError(
            f"No rows found for store_nbr={store_nbr}, item_nbr={item_nbr}."
        )

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("date")

    # Negative sales (returns) -> 0, then round to whole units (matches DQN)
    df["unit_sales"] = df["unit_sales"].clip(lower=0).round()

    full_range = pd.date_range(
        df["date"].min(),
        df["date"].max(),
        freq="D"
    )

    df = df.set_index("date").reindex(full_range)

    df["unit_sales"] = df["unit_sales"].fillna(0)
    df["onpromotion"] = 0
    df.index.name = "date"

    df[["unit_sales", "onpromotion"]].to_csv(out_path)

    print(f"Saved {len(df)} daily rows to {out_path}")
    print(df["unit_sales"].describe())

    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to raw train.csv")
    ap.add_argument("--store", type=int, required=True)
    ap.add_argument("--item", type=int, required=True)
    ap.add_argument("--out", default="sku_demand.csv")
    args = ap.parse_args()

    prepare_sku_series(args.csv, args.store, args.item, args.out)