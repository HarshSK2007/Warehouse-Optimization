"""Inventory simulation and demand loading for the DDPG benchmark."""

import numpy as np
import pandas as pd


HOLDING_COST_PER_UNIT = 0.5
STOCKOUT_COST_PER_UNIT = 3.0
ORDERING_COST = 20.0
ORDER_COST_PER_UNIT = 0.1
START_STOCK = 100.0
MAX_STOCK = 300.0
MAX_ORDER_QTY = 100.0


def daily_demand(sales):
    sales = sales.sort_values("date").set_index("date")["unit_sales"]
    dates = pd.date_range(sales.index.min(), sales.index.max(), freq="D")
    demand = sales.clip(lower=0).round().reindex(dates).fillna(0)
    return demand.to_numpy(dtype=np.float32), dates


def load_demand_series(path, store_nbr, item_nbr, chunksize=500_000):
    """Read one SKU from the raw Favorita CSV without loading the whole file."""
    chunks = []
    for i, chunk in enumerate(pd.read_csv(
        path,
        usecols=["date", "store_nbr", "item_nbr", "unit_sales"],
        dtype={"store_nbr": "int32", "item_nbr": "int64", "unit_sales": "float32"},
        chunksize=chunksize,
    )):
        if i % 50 == 0:
            print(f"Scanning chunk {i} ({i * chunksize:,} rows so far)...")
        filtered = chunk.loc[
            (chunk["store_nbr"] == store_nbr) & (chunk["item_nbr"] == item_nbr),
            ["date", "unit_sales"],
        ]
        if not filtered.empty:
            chunks.append(filtered)

    if not chunks:
        raise ValueError(f"No demand rows found for store {store_nbr}, item {item_nbr}.")

    sales = pd.concat(chunks, ignore_index=True)
    sales["date"] = pd.to_datetime(sales["date"])
    return daily_demand(sales)


def load_prepared_demand(path):
    """Read the daily demand CSV produced by the SAC preparation script."""
    sales = pd.read_csv(path, usecols=["date", "unit_sales"], parse_dates=["date"])
    if sales.empty:
        raise ValueError("The prepared demand CSV is empty.")
    return daily_demand(sales)


class InventoryEnv:
    """Simulate daily demand followed by a capacity-limited replenishment."""

    def __init__(self, demand_series, episode_length=None, random_start=True,
                 max_stock=MAX_STOCK, max_order_qty=MAX_ORDER_QTY,
                 holding_cost=HOLDING_COST_PER_UNIT, stockout_cost=STOCKOUT_COST_PER_UNIT,
                 end_idx=None):
        self.demand = demand_series
        self.end_idx = len(demand_series) if end_idx is None else end_idx
        if not 0 < self.end_idx <= len(demand_series):
            raise ValueError("An episode must end within the demand series.")
        self.episode_length = self.end_idx if episode_length is None else episode_length
        if self.episode_length <= 0:
            raise ValueError("Episode length must be positive.")
        self.random_start = random_start
        self.max_stock = max_stock
        self.max_order_qty = max_order_qty
        self.holding_cost = holding_cost
        self.stockout_cost = stockout_cost

    def reset(self, start_idx=0, start_stock=START_STOCK):
        if self.random_start:
            last_start = max(0, self.end_idx - self.episode_length)
            start_idx = np.random.randint(0, last_start + 1)
        if not 0 <= start_idx < self.end_idx:
            raise ValueError("Episode start must precede its end.")
        self.start_idx = start_idx
        self.stock = float(start_stock)
        self.t = 0
        return self._state()

    def _rolling_avg(self, window):
        idx = self.start_idx + self.t
        lo = max(0, idx - window)
        hist = self.demand[lo:idx]
        return float(hist.mean()) if len(hist) else 0.0

    def _state(self):
        return np.array([
            self.stock / self.max_stock,
            self._rolling_avg(7) / 60.0,
            self._rolling_avg(3) / 60.0,
        ], dtype=np.float32)

    def step(self, order_qty):
        order_qty = float(np.clip(order_qty, 0.0, self.max_order_qty))

        idx = self.start_idx + self.t
        demand = float(self.demand[idx])
        stock_before_demand = self.stock
        stock_after_demand = max(stock_before_demand - demand, 0.0)
        shortfall = max(demand - stock_before_demand, 0.0)
        stock_after_order = min(stock_after_demand + order_qty, self.max_stock)
        received = stock_after_order - stock_after_demand

        holding_cost = self.holding_cost * stock_after_demand
        stockout_cost = self.stockout_cost * shortfall
        ordering_cost = 0.0
        if received >= 1.0:
            ordering_cost = ORDERING_COST + ORDER_COST_PER_UNIT * received
        total_cost = holding_cost + stockout_cost + ordering_cost

        self.stock = stock_after_order
        self.t += 1
        done = self.t >= self.episode_length or idx + 1 >= self.end_idx

        info = {
            "day": idx,
            "demand": demand,
            "stock_before_demand": stock_before_demand,
            "stock_after_demand": stock_after_demand,
            "order_qty": received,
            "stock_after_order": stock_after_order,
            "shortfall": shortfall,
            "holding_cost": holding_cost,
            "stockout_cost": stockout_cost,
            "ordering_cost": ordering_cost,
            "total_cost": total_cost,
        }
        return self._state(), -total_cost / 100.0, done, info
