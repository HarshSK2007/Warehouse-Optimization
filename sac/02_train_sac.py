"""
02_train_sac.py

SAC Inventory Policy
=====================
Follows the same group-wide convention as the DQN script:

  - Holding cost:   0.5 per unit per day (stock after demand, before order)
  - Stockout cost:  3.0 per missing unit
  - Ordering cost:  K + c*q per order with >=1 unit received (K=20, c=0.1)
  - Starting stock: 100, max stock: 300
  - Demand:         rounded to whole units, negatives set to 0
  - Train on days before 2017-01-01, test on 2017-01-01 onwards
  - Reports total cost, cost per day, and the holding/stockout/ordering
    breakdown for ALL DAYS and TEST

Training uses 180-day episodes restricted to the train period.
"""

import argparse
import numpy as np
import pandas as pd

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from inventory_env import InventoryEnv

SPLIT_DATE = "2017-01-01"
START_STOCK = 100.0


def make_env(demand_csv, episode_length=None, end_idx=None, random_start=True):
    return Monitor(
        InventoryEnv(
            demand_csv=demand_csv,
            max_inventory=300.0,
            max_order_qty=300.0,
            holding_cost_per_unit=0.5,
            stockout_penalty_per_unit=3.0,
            ordering_cost=20.0,
            order_cost_per_unit=0.1,
            starting_inventory=START_STOCK,
            episode_length=episode_length,
            end_idx=end_idx,
            random_start=random_start,
        )
    )


def get_split_idx(demand_csv, split_date=SPLIT_DATE):
    dates = pd.read_csv(demand_csv, usecols=["date"], parse_dates=["date"])["date"]
    return int(dates.searchsorted(pd.Timestamp(split_date)))


def evaluate(model, demand_csv, start_idx, end_idx, label, log_path):
    n_days = end_idx - start_idx

    env = make_env(
        demand_csv,
        episode_length=n_days,
        end_idx=end_idx,
        random_start=False,
    )

    obs, _ = env.reset(options={"start_idx": start_idx, "start_inventory": START_STOCK})

    total_reward = 0.0
    total_demand = 0.0
    total_unmet = 0.0
    total_holding = 0.0
    total_stockout = 0.0
    total_ordering = 0.0
    total_ordered = 0.0

    stockout_days = 0
    orders_placed = 0
    total_days = 0

    log_rows = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        total_reward += reward

        total_demand += info["demand"]
        total_unmet += info["shortfall"]
        total_holding += info["holding_cost"]
        total_stockout += info["stockout_cost"]
        total_ordering += info["ordering_cost"]
        total_ordered += info["order_qty"]
        total_days += 1

        if info["shortfall"] > 0:
            stockout_days += 1
        if info["order_qty"] > 0.5:
            orders_placed += 1

        log_rows.append(info)

    total_cost = total_holding + total_stockout + total_ordering

    fill_rate = 1.0 - total_unmet / max(total_demand, 1e-6)
    stockout_rate = 100.0 * stockout_days / max(total_days, 1)

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(log_path, index=False)

    print(f"\n--- RESULTS: {label}, SAC ({total_days} days) ---")
    print(f"Total cost:        {total_cost:,.2f}")
    print(f"Cost per day:      {total_cost / total_days:,.4f}")
    print(f"  - Holding cost:  {total_holding:,.2f}")
    print(f"  - Stockout cost: {total_stockout:,.2f}")
    print(f"  - Ordering cost: {total_ordering:,.2f}  ({orders_placed} orders)")
    print(f"Total units ordered: {total_ordered:,.2f}")
    print(f"Stockout rate:     {stockout_rate:.3f}%")
    print(f"Fill rate:         {100.0 * fill_rate:.3f}%")
    print(f"Total reward:      {total_reward:.2f}")
    print(f"Day-by-day log saved to {log_path}")

    return {
        "total_cost": total_cost,
        "cost_per_day": total_cost / total_days,
        "holding_cost": total_holding,
        "stockout_cost": total_stockout,
        "ordering_cost": total_ordering,
        "stockout_rate_pct": stockout_rate,
        "fill_rate_pct": 100.0 * fill_rate,
        "total_units_ordered": total_ordered,
        "orders_placed": orders_placed,
        "total_reward": total_reward,
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--demand", default="sac_sku_demand.csv", help="Prepared SAC demand CSV")
    parser.add_argument("--timesteps", type=int, default=50000, help="Number of SAC training timesteps")
    parser.add_argument("--save", default="sac_inventory_model.zip", help="Saved SAC model filename")
    parser.add_argument("--log_all", default="log_2_fast_item_SAC_ALL.csv", help="ALL DAYS log filename")
    parser.add_argument("--log_test", default="log_2_fast_item_SAC_TEST.csv", help="TEST log filename")
    args = parser.parse_args()

    split_idx = get_split_idx(args.demand)

    full_dates = pd.read_csv(args.demand, usecols=["date"], parse_dates=["date"])["date"]
    n = len(full_dates)

    print(f"\nTrain: days 0..{split_idx - 1} (before {SPLIT_DATE}) | "
          f"Test: days {split_idx}..{n - 1} ({n - split_idx} days)")

    # ========================================
    # TRAINING ENVIRONMENT — restricted to train period only (before SPLIT_DATE)
    # ========================================
    train_env = make_env(
        args.demand,
        episode_length=180,
        end_idx=split_idx,
        random_start=True,
    )

    print("========================================")
    print("          SAC TRAINING")
    print("========================================")
    print(f"Demand file:     {args.demand}")
    print(f"Timesteps:       {args.timesteps}")
    print("Episode length:  180 days (train period only)")
    print("Device:          CPU")
    print("========================================\n")

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=20000,
        learning_starts=2000,
        batch_size=64,
        tau=0.005,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[64, 64]),
        verbose=1,
        device="cpu",
    )

    model.learn(total_timesteps=args.timesteps, log_interval=100)
    model.save(args.save)

    print(f"\nSaved trained SAC model to {args.save}")

    # ========================================
    # EVALUATION — ALL DAYS and TEST, matching DQN exactly
    # ========================================
    print("\nRunning evaluation...")

    evaluate(model, args.demand, 0, n, "ALL DAYS", args.log_all)
    evaluate(model, args.demand, split_idx, n, "TEST", args.log_test)
