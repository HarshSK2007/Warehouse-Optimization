from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class InventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        demand_csv: str,
        max_inventory: float = 300.0,
        max_order_qty: float = 100.0,
        holding_cost_per_unit: float = 0.5,
        stockout_penalty_per_unit: float = 3.0,
        ordering_cost: float = 20.0,          # K: fixed fee per order (>=1 unit received)
        order_cost_per_unit: float = 0.1,     # c: extra cost per unit ordered
        episode_length: int | None = None,
        starting_inventory: float = 100.0,
        end_idx: int | None = None,           # episodes may never run past this index
        random_start: bool = True,            # True for training, False for fixed-start eval
        seed: int | None = None,
    ):
        super().__init__()

        df = pd.read_csv(
            demand_csv,
            parse_dates=["date"]
        ).sort_values("date").reset_index(drop=True)

        # Negative sales = returns -> 0, then round to whole units (matches DQN)
        df["unit_sales"] = df["unit_sales"].clip(lower=0).round()

        self.demand = df["unit_sales"].to_numpy(dtype=np.float32)
        self.dates = df["date"].to_numpy()  # exposed so training script can compute split_idx

        if len(self.demand) < 30:
            raise ValueError(
                "Demand series too short for meaningful episodes."
            )

        self.n = len(self.demand)

        self.max_inventory = max_inventory
        self.max_order_qty = max_order_qty

        self.holding_cost_per_unit = holding_cost_per_unit
        self.stockout_penalty_per_unit = stockout_penalty_per_unit
        self.ordering_cost = ordering_cost
        self.order_cost_per_unit = order_cost_per_unit

        self.starting_inventory = starting_inventory

        # end_idx: episodes (train or eval) may never run past this index
        self.end_idx = end_idx if end_idx is not None else self.n

        self.episode_length = (
            episode_length
            if episode_length is not None
            else self.end_idx
        )

        self.random_start = random_start

        self.max_daily_demand = max(float(self.demand.max()), 1.0)

        # SAC action space: continuous, -1 -> 0 units, +1 -> max_order_qty units
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # State: [stock/max_inventory, avg7/60, avg3/60]
        self.observation_space = spaces.Box(
            low=0.0, high=np.inf, shape=(3,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)

        self.reset(seed=seed)

    # ------------------------------------------------------------
    # STATE
    # ------------------------------------------------------------
    def _rolling_average(self, window: int) -> float:
        idx = self.start_idx + self.t
        lo = max(0, idx - window)
        history = self.demand[lo:idx]
        return float(history.mean()) if len(history) else 0.0

    def _get_obs(self):
        avg7 = self._rolling_average(7)
        avg3 = self._rolling_average(3)

        return np.array(
            [
                self.inventory / self.max_inventory,
                avg7 / 60.0,
                avg3 / 60.0,
            ],
            dtype=np.float32
        )

    # ------------------------------------------------------------
    # RESET
    #
    # Training: random_start=True picks a random start_idx within the
    #           allowed range (so training episodes never run past end_idx).
    # Evaluation: random_start=False uses options["start_idx"] (default 0)
    #           and always resets inventory to starting_inventory (100),
    #           matching the DQN evaluate() convention exactly.
    # ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        options = options or {}

        if self.random_start:
            hi = max(1, self.end_idx - self.episode_length)
            self.start_idx = int(self._rng.integers(0, hi))
        else:
            self.start_idx = int(options.get("start_idx", 0))

        self.inventory = float(options.get("start_inventory", self.starting_inventory))

        self.t = 0
        self.steps_taken = 0

        return self._get_obs(), {}

    # ------------------------------------------------------------
    # STEP
    # ------------------------------------------------------------
    def step(self, action):
        action_value = float(action[0])

        order_qty = (action_value + 1.0) / 2.0 * self.max_order_qty
        order_qty = float(np.clip(order_qty, 0.0, self.max_order_qty))

        idx = self.start_idx + self.t
        demand_today = float(self.demand[idx]) if idx < self.n else 0.0

        stock_before_demand = self.inventory
        stock_after_demand = max(stock_before_demand - demand_today, 0.0)
        shortfall = max(demand_today - stock_before_demand, 0.0)

        stock_after_order = min(stock_after_demand + order_qty, self.max_inventory)

        # Units actually received (requests beyond max_inventory are clipped)
        effective_order = stock_after_order - stock_after_demand

        if effective_order >= 1.0:
            ordering_cost = self.ordering_cost + self.order_cost_per_unit * effective_order
        else:
            effective_order = 0.0
            ordering_cost = 0.0

        holding_cost = self.holding_cost_per_unit * stock_after_demand
        stockout_cost = self.stockout_penalty_per_unit * shortfall

        total_cost = holding_cost + stockout_cost + ordering_cost
        reward = -total_cost / 100.0

        self.inventory = stock_after_order

        self.t += 1
        self.steps_taken += 1

        terminated = False
        truncated = (
            self.steps_taken >= self.episode_length
            or idx + 1 >= self.end_idx
        )

        info = {
            "day": idx,
            "demand": demand_today,
            "stock_before_demand": stock_before_demand,
            "stock_after_demand": stock_after_demand,
            "order_qty": effective_order,
            "stock_after_order": stock_after_order,
            "shortfall": shortfall,
            "holding_cost": holding_cost,
            "stockout_cost": stockout_cost,
            "ordering_cost": ordering_cost,
            "total_cost": total_cost,
        }

        return self._get_obs(), reward, terminated, truncated, info