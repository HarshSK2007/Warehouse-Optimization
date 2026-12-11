"""
inventory_env.py

Gymnasium environment for single-item inventory control. Shared by PPO
and DQN so both learn in the SAME world as the (s,S) baseline.

STATE  : [stock / MAX_STOCK, 7-day avg demand / demand_scale,
          3-day avg demand / demand_scale]
ACTION : order quantity from {0, 10, 20, ..., MAX_STOCK}
REWARD : -(holding + stockout + ordering cost K + c*q) / 100

Daily timing is identical to sS_policy.run_s_S_policy:
demand first -> costs on post-demand stock -> order arrives end of day.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from config import (HOLDING_COST_PER_UNIT_PER_DAY, STOCKOUT_COST_PER_UNIT,
                    FIXED_ORDER_COST, ORDER_COST_PER_UNIT,
                    STARTING_STOCK, MAX_STOCK)


class InventoryEnv(gym.Env):
    def __init__(self, demand_series,
                 holding_cost=HOLDING_COST_PER_UNIT_PER_DAY,
                 stockout_cost=STOCKOUT_COST_PER_UNIT,
                 fixed_order_cost=FIXED_ORDER_COST,
                 order_cost_per_unit=ORDER_COST_PER_UNIT,
                 starting_stock=STARTING_STOCK, max_stock=MAX_STOCK,
                 demand_scale=60.0,
                 episode_length=None, random_start=False,
                 warmup_history=None):
        """
        episode_length : None = one episode covers the whole series
                         (use for evaluation). An int = random windows of
                         that many days (use for training, so the agent
                         can't just memorise one fixed sequence).
        random_start   : if True, each training episode also starts with
                         a random stock level, so the agent learns what to
                         do from any situation, not only from stock=100.
        warmup_history : demand from just before the series (e.g. the last
                         7 train days when evaluating on test), so the
                         first day's moving averages aren't zero.
        """
        super().__init__()
        self.demand_series = list(demand_series)
        self.holding_cost = holding_cost
        self.stockout_cost = stockout_cost
        self.fixed_order_cost = fixed_order_cost
        self.order_cost_per_unit = order_cost_per_unit
        self.starting_stock = starting_stock
        self.max_stock = max_stock
        self.demand_scale = demand_scale
        self.episode_length = episode_length
        self.random_start = random_start
        self.warmup_history = list(warmup_history) if warmup_history else []

        # Orders up to full capacity, so PPO can reach any level (s,S) can.
        self.order_choices = list(range(0, max_stock + 1, 10))
        self.action_space = spaces.Discrete(len(self.order_choices))
        self.observation_space = spaces.Box(low=0.0, high=np.inf, shape=(3,),
                                            dtype=np.float32)

        self.start_idx = 0
        self.t = 0
        self.stock = starting_stock
        self.demand_history = []

    def _get_obs(self):
        last_7 = self.demand_history[-7:] or [0]
        last_3 = self.demand_history[-3:] or [0]
        return np.array([
            self.stock / self.max_stock,
            (sum(last_7) / len(last_7)) / self.demand_scale,
            (sum(last_3) / len(last_3)) / self.demand_scale,
        ], dtype=np.float32)

    def _horizon(self):
        if self.episode_length is None:
            return len(self.demand_series)
        return min(self.episode_length, len(self.demand_series))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        horizon = self._horizon()

        if self.episode_length is not None:
            self.start_idx = int(self.np_random.integers(0, len(self.demand_series) - horizon + 1))
            self.demand_history = self.demand_series[max(0, self.start_idx - 7):self.start_idx]
        else:
            self.start_idx = 0
            self.demand_history = self.warmup_history[-7:]

        if self.random_start:
            self.stock = int(self.np_random.integers(0, self.max_stock // 2 + 1))
        else:
            self.stock = self.starting_stock
        return self._get_obs(), {}

    def step(self, action):
        order_qty = self.order_choices[int(action)]

        # 1. Today's demand is served from current stock
        demand = max(0, self.demand_series[self.start_idx + self.t])
        sold = min(self.stock, demand)
        stockout_units = demand - sold
        self.stock -= sold

        # 2. Costs on stock after demand, before the order arrives
        holding = self.stock * self.holding_cost
        stockout = stockout_units * self.stockout_cost

        # 3. Order arrives at end of day (usable from tomorrow), capped by capacity
        stock_before_order = self.stock
        self.stock = min(self.stock + order_qty, self.max_stock)
        received = self.stock - stock_before_order
        ordering = (self.fixed_order_cost + self.order_cost_per_unit * received) if received >= 1 else 0.0

        cost = holding + stockout + ordering
        reward = -cost / 100.0

        self.demand_history.append(demand)
        self.t += 1
        end = self.t >= self._horizon()
        # Training windows are cut off by a time limit -> truncated;
        # running off the end of the real series -> terminated.
        truncated = end and self.episode_length is not None
        terminated = end and self.episode_length is None

        info = {
            "demand": demand,
            "order_qty": received,
            "requested_order_qty": order_qty,
            "stockout_units": stockout_units,
            "stock_after_demand_before_order": stock_before_order,
            "stock_after_order": self.stock,
            "holding_cost": holding,
            "stockout_cost": stockout,
            "ordering_cost": ordering,
            "cost_today": cost,
        }
        return self._get_obs(), reward, terminated, truncated, info
