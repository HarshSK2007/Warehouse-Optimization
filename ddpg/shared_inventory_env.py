"""
shared_inventory_env.py

Canonical inventory environment for the RL benchmark
(see project_plan_ddpg_inventory.md, section 4.1). This is the single
source of truth for the "fair" convention. DDPG is built against this
module directly (project plan, section 4.2 / Next Objectives step 1-2).

DQN, PPO, and the (s,S) baselines are NOT switched over to this module.
Per the project plan they instead get a short list of line-level diffs
(section 4.2) applied to their own existing scripts for the final
comparison run - this file doesn't change anyone else's already-working
results.

Canonical rules encoded here:
  1. Order timing: demand is subtracted from stock FIRST; any order
     placed today only becomes available stock from the NEXT step
     onward (matches baseline_3/4).
  2. Costs: h = 0.5 (holding), b = 3.0 (stockout) - fixed, not guessed.
  3. Holding cost is charged on stock AFTER demand is subtracted,
     BEFORE today's order is added.
  4. Starting stock: 100.
  5. Negative demand (returns) is clipped to 0 at load time.
  6. State vector: [stock/max_stock, avg7/60, avg3/60] (DQN's state).
  7. Max stock cap: 300 - also used to normalize state and bound orders.
  8. step() returns per-day info matching the column shape DQN's log
     already uses, so results drop into one shared comparison table.

NOTE ON CALENDAR GAPS (project plan, section 6, open question 2):
this is NOT resolved here. load_demand_series() exposes an opt-in
reindex_calendar flag, defaulting to False so behavior matches DQN's
existing loader unless someone deliberately turns it on after checking
the real train.csv for missing dates. Flipping it on changes the length
of the evaluated sequence, so don't enable it for just one method's
run without re-running everything else the same way.
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Canonical constants (project plan, section 4.1)
# ----------------------------------------------------------------------
HOLDING_COST_PER_UNIT = 0.5
STOCKOUT_COST_PER_UNIT = 3.0
START_STOCK = 100.0
MAX_STOCK = 300.0
MAX_ORDER_QTY = 100.0  # DDPG's continuous action is bounded [0, 100] (plan section 5.1)


def load_demand_series(path, store_nbr, item_nbr, chunksize=500_000,
                        reindex_calendar=False):
    """
    Chunked load + filter, structurally identical to dqn_inventory.py's
    load_demand_series() so the two loaders can't silently diverge.

    reindex_calendar=False (default): behaves exactly like DQN's loader -
    only rows that exist in train.csv are kept, in date order. If a
    store/item has zero-sale days with no row at all, those days are
    silently skipped (see project plan, section 3.2, "Calendar gaps").

    reindex_calendar=True: fills any missing calendar day with 0 demand
    before returning, using the same approach as 01_prepare_data_sac.py.
    Only turn this on after checking the real train.csv for gaps, and
    apply it consistently across every method being compared.
    """
    chunks = []
    for i, chunk in enumerate(pd.read_csv(
            path,
            usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
            dtype={"store_nbr": "int32", "item_nbr": "int32", "unit_sales": "float32",
                   "onpromotion": "object"},
            chunksize=chunksize,
            low_memory=False)):
        if i % 50 == 0:
            print(f"scanning chunk {i} ({i * chunksize:,} rows so far)...")
        filtered = chunk[(chunk.store_nbr == store_nbr) & (chunk.item_nbr == item_nbr)]
        if not filtered.empty:
            chunks.append(filtered)

    df = pd.concat(chunks, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Canonical rule 5: returns show up as negative unit_sales - floor demand at 0.
    df["unit_sales"] = df["unit_sales"].clip(lower=0)

    if reindex_calendar:
        full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
        df = df.set_index("date").reindex(full_range)
        df["unit_sales"] = df["unit_sales"].fillna(0)
        df.index.name = "date"
        df = df.reset_index()

    print(f"Found {len(df)} days of demand data (reindex_calendar={reindex_calendar}).")
    print(df[["date", "unit_sales"]].head())
    return df["unit_sales"].to_numpy(dtype=np.float32)


class InventoryEnv:
    """
    Canonical inventory environment.

    order_qty passed to step() is a raw quantity (float or int) - this
    is deliberately action-space-agnostic so it works for a continuous
    agent (DDPG) or, in principle, a discrete agent that maps an action
    index to a quantity before calling step().
    """

    def __init__(self, demand_series, episode_length=None, random_start=True,
                 max_stock=MAX_STOCK, max_order_qty=MAX_ORDER_QTY,
                 holding_cost=HOLDING_COST_PER_UNIT, stockout_cost=STOCKOUT_COST_PER_UNIT):
        self.demand = demand_series
        self.n = len(demand_series)
        self.episode_length = episode_length or self.n
        self.random_start = random_start
        self.max_stock = max_stock
        self.max_order_qty = max_order_qty
        self.holding_cost = holding_cost
        self.stockout_cost = stockout_cost

    def reset(self, start_idx=0, start_stock=START_STOCK):
        if self.random_start:
            hi = max(1, self.n - self.episode_length)
            self.start_idx = np.random.randint(0, hi)
            self.stock = float(np.random.randint(0, 60))  # randomized init -> better state coverage
        else:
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
        avg7 = self._rolling_avg(7)
        avg3 = self._rolling_avg(3)
        return np.array([
            self.stock / self.max_stock,
            avg7 / 60.0,
            avg3 / 60.0,
        ], dtype=np.float32)

    def step(self, order_qty):
        order_qty = float(np.clip(order_qty, 0.0, self.max_order_qty))

        idx = self.start_idx + self.t
        d = float(self.demand[idx]) if idx < self.n else 0.0

        # Canonical rule 1: demand hits stock FIRST.
        stock_after_demand = max(self.stock - d, 0.0)
        shortfall = max(d - self.stock, 0.0)

        # Canonical rule 3: holding cost on stock_after_demand, before order arrives.
        holding_cost_today = self.holding_cost * stock_after_demand
        stockout_cost_today = self.stockout_cost * shortfall
        cost = holding_cost_today + stockout_cost_today
        reward = -cost / 100.0  # same scaling convention as DQN/PPO (plan section 5.1)

        # Order becomes available only in the resulting stock from this step
        # onward - it helps starting tomorrow, not today.
        stock_after_order = min(stock_after_demand + order_qty, self.max_stock)

        self.stock = stock_after_order
        self.t += 1
        done = (self.t >= self.episode_length) or (idx + 1 >= self.n)

        info = dict(
            day=idx, demand=d,
            stock_after_demand=stock_after_demand,
            order_qty=order_qty,
            stock_after_order=stock_after_order,
            shortfall=shortfall,
            holding_cost=holding_cost_today,
            stockout_cost=stockout_cost_today,
            total_cost=cost,
        )
        return self._state(), reward, done, info
