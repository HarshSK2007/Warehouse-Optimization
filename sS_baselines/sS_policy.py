"""
sS_policy.py

The (s,S) simulation and grid search, shared by all baseline scripts
and by train_ppo.py (so PPO is always compared to the SAME baseline).

Daily timing (identical to InventoryEnv):
  1. today's demand is served from current stock
  2. holding cost on stock left after demand; stockout cost on unmet demand
  3. if stock < s, order up to S; ordering cost K + c*q charged;
     the order arrives at end of day and is available from tomorrow
"""

import itertools
import pandas as pd
from config import (HOLDING_COST_PER_UNIT_PER_DAY, STOCKOUT_COST_PER_UNIT,
                    FIXED_ORDER_COST, ORDER_COST_PER_UNIT,
                    STARTING_STOCK, MAX_STOCK)


def run_s_S_policy(demand_series, s, S, starting_stock=STARTING_STOCK, keep_log=False):
    stock = starting_stock
    holding = stockout = ordering = 0.0
    units_ordered = n_orders = 0
    log = []

    for day, demand in enumerate(demand_series):
        demand = max(0, demand)
        sold = min(stock, demand)
        short = demand - sold
        stock -= sold

        h = stock * HOLDING_COST_PER_UNIT_PER_DAY
        p = short * STOCKOUT_COST_PER_UNIT

        stock_before_order = stock
        order_qty = 0
        if stock < s:
            order_qty = min(S, MAX_STOCK) - stock
        o = (FIXED_ORDER_COST + ORDER_COST_PER_UNIT * order_qty) if order_qty >= 1 else 0.0
        stock += order_qty

        holding += h
        stockout += p
        ordering += o
        units_ordered += order_qty
        n_orders += int(order_qty > 0)

        if keep_log:
            log.append({"day": day, "demand": demand, "stockout_units": short,
                        "stock_after_demand_before_order": stock_before_order,
                        "order_qty": order_qty, "stock_after_order": stock,
                        "cost_today": h + p + o})

    return {
        "total_cost": holding + stockout + ordering,
        "holding_cost": holding,
        "stockout_cost": stockout,
        "ordering_cost": ordering,
        "units_ordered": units_ordered,
        "n_orders": n_orders,
        "n_days": len(demand_series),
        "log": pd.DataFrame(log) if keep_log else None,
    }


def grid_search(demand_series, s_values=range(0, MAX_STOCK + 1, 5),
                S_values=range(5, MAX_STOCK + 1, 5)):
    """Tries every (s, S) with s < S and returns all results, best first."""
    rows = []
    for s, S in itertools.product(s_values, S_values):
        if S <= s:
            continue
        r = run_s_S_policy(demand_series, s, S)
        r.pop("log")
        rows.append({"s": s, "S": S, **r})
    return pd.DataFrame(rows).sort_values("total_cost").reset_index(drop=True)


def print_result(title, r):
    n = max(1, r["n_days"])
    print(f"\n--- {title} ---")
    print(f"Days simulated:   {r['n_days']}")
    print(f"Total cost:       {r['total_cost']:.2f}   ({r['total_cost'] / n:.2f} per day)")
    print(f"  Holding cost:   {r['holding_cost']:.2f}")
    print(f"  Stockout cost:  {r['stockout_cost']:.2f}")
    print(f"  Ordering cost:  {r['ordering_cost']:.2f}  ({r['n_orders']} orders)")
    print(f"Units ordered:    {r['units_ordered']}")
