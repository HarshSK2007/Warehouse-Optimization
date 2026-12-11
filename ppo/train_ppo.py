"""
train_ppo.py

Trains PPO on the TRAIN period, then scores it next to the best (s,S)
(tuned on the same TRAIN period) on ALL DAYS and on the unseen TEST period.

    pip install gymnasium stable-baselines3 torch pandas
"""

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from config import FAST_ITEM
from data_utils import load_all
from inventory_env import InventoryEnv
from sS_policy import grid_search, run_s_S_policy, print_result

TOTAL_TIMESTEPS = 500_000
EPISODE_LENGTH = 365     # training episodes are random 1-year windows
N_ENVS = 4               # parallel environments -> more varied experience
SEED = 0                 # rerun with 1, 2 ... and report mean +/- std


def evaluate(model, demand_series, warmup_history=None, save_log_path=None):
    """One deterministic pass over the series; returns a cost breakdown
    in the same format as sS_policy.run_s_S_policy."""
    env = InventoryEnv(demand_series, warmup_history=warmup_history)
    obs, _ = env.reset()
    totals = {"holding_cost": 0.0, "stockout_cost": 0.0, "ordering_cost": 0.0,
              "units_ordered": 0, "n_orders": 0}
    log = []
    done, day = False, 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        totals["holding_cost"] += info["holding_cost"]
        totals["stockout_cost"] += info["stockout_cost"]
        totals["ordering_cost"] += info["ordering_cost"]
        totals["units_ordered"] += info["order_qty"]
        totals["n_orders"] += int(info["order_qty"] > 0)
        log.append({"day": day, **{k: info[k] for k in (
            "demand", "stockout_units", "stock_after_demand_before_order",
            "order_qty", "stock_after_order", "cost_today")}})
        day += 1
        done = terminated or truncated

    totals["total_cost"] = (totals["holding_cost"] + totals["stockout_cost"]
                            + totals["ordering_cost"])
    totals["n_days"] = day
    if save_log_path:
        pd.DataFrame(log).to_csv(save_log_path, index=False)
        print(f"Day-by-day log saved to {save_log_path}")
    return totals


if __name__ == "__main__":
    full, train, test = load_all(*FAST_ITEM)

    # ---- Baseline: best (s,S) tuned on train only ----
    print("\nTuning (s,S) baseline on TRAIN period...")
    best = grid_search(train).iloc[0]
    best_s, best_S = int(best["s"]), int(best["S"])
    sS_full = run_s_S_policy(full, best_s, best_S)
    sS_test = run_s_S_policy(test, best_s, best_S)

    # ---- PPO training on random windows of the train period ----
    vec_env = make_vec_env(
        InventoryEnv, n_envs=N_ENVS, seed=SEED,
        env_kwargs=dict(demand_series=train, episode_length=EPISODE_LENGTH,
                        random_start=True),
    )
    model = PPO("MlpPolicy", vec_env, verbose=1, seed=SEED)
    print(f"\nTraining PPO for {TOTAL_TIMESTEPS:,} steps (seed {SEED})...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_name = f"ppo_inventory_{TOTAL_TIMESTEPS}_seed{SEED}"
    model.save(model_name)
    print(f"Model saved as {model_name}.zip")

    # ---- Evaluation ----
    ppo_full = evaluate(model, full, save_log_path=f"log_ppo_all_days_seed{SEED}.csv")
    ppo_test = evaluate(model, test, warmup_history=train[-7:])

    print_result("PPO, ALL DAYS", ppo_full)
    print_result(f"Best (s={best_s}, S={best_S}), ALL DAYS", sS_full)
    print_result("PPO, TEST period only (unseen)", ppo_test)
    print_result(f"Best (s={best_s}, S={best_S}), TEST period only (unseen)", sS_test)

    for name, p, b in [("ALL DAYS", ppo_full, sS_full), ("TEST only", ppo_test, sS_test)]:
        diff = b["total_cost"] - p["total_cost"]
        print(f"\nPPO vs (s,S), {name}: {diff:+.2f} saved "
              f"({100 * diff / b['total_cost']:+.1f}%)  [positive = PPO better]")
