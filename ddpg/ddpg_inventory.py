"""Train and benchmark a continuous DDPG policy for Favorita inventory.

Training uses up to 180-day episodes before 2017-01-01. Deterministic
evaluation reports all days and the held-out period with the same cost
convention used by the DQN and SAC scripts.
"""

import argparse

import numpy as np
import pandas as pd
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

from shared_inventory_env import (
    InventoryEnv,
    load_demand_series,
    load_prepared_demand,
    START_STOCK,
    MAX_STOCK,
    MAX_ORDER_QTY,
)

# ----------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------
TRAIN_CSV = "train.csv"
STORE_NBR = 2
ITEM_NBR = 261052
SPLIT_DATE = "2017-01-01"

EPISODES        = 6000           # tune as needed; DQN used 6000 for its final run
EPISODE_LENGTH  = 180            # ~6 months per training episode (bootstrapped window),
                                  # matches DQN's training structure (plan section 5.2)
GAMMA           = 0.99
ACTOR_LR        = 1e-4
CRITIC_LR       = 1e-3
TAU             = 0.005          # Polyak soft-update rate
BATCH_SIZE      = 64
BUFFER_SIZE     = 20000

# Ornstein-Uhlenbeck exploration noise (better fit than plain Gaussian
# for autocorrelated demand, per plan section 5.2)
OU_THETA        = 0.15
OU_SIGMA_START  = 20.0           # in raw order-quantity units (action range is [0, 100])
OU_SIGMA_END    = 2.0
OU_SIGMA_DECAY_EPISODES = 3000   # anneal noise over most of training
OU_MU           = 0.0

STATE_DIM = 3
ACTION_DIM = 1

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# 1. ACTOR / CRITIC NETWORKS
# ----------------------------------------------------------------------
class Actor(nn.Module):
    """3 -> 64 -> 64 -> 1, tanh output scaled/shifted into [0, MAX_ORDER_QTY]."""

    def __init__(self, state_dim, max_order_qty=MAX_ORDER_QTY):
        super().__init__()
        self.max_order_qty = max_order_qty
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh(),
        )

    def forward(self, x):
        tanh_out = self.net(x)                       # in [-1, 1]
        return (tanh_out + 1.0) / 2.0 * self.max_order_qty  # -> [0, max_order_qty]


class Critic(nn.Module):
    """concat(state, action) -> 64 -> 64 -> 1 Q-value estimate."""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


def soft_update(target_net, source_net, tau):
    for target_param, param in zip(target_net.parameters(), source_net.parameters()):
        target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


# ----------------------------------------------------------------------
# 2. ORNSTEIN-UHLENBECK NOISE
# ----------------------------------------------------------------------
class OUNoise:
    def __init__(self, mu=OU_MU, theta=OU_THETA, sigma=OU_SIGMA_START):
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn()
        self.state = self.state + dx
        return self.state


# ----------------------------------------------------------------------
# 3. REPLAY BUFFER (same deque-based structure as DQN's, reused as-is)
# ----------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, *transition):
        self.buf.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = zip(*batch)
        return (np.array(s), np.array(a, dtype=np.float32), np.array(r, dtype=np.float32),
                np.array(s2), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


# ----------------------------------------------------------------------
# 4. TRAINING LOOP
# ----------------------------------------------------------------------
def train_ddpg(demand_series, train_end_idx, episodes=EPISODES):
    env = InventoryEnv(demand_series, episode_length=EPISODE_LENGTH, end_idx=train_end_idx)

    actor = Actor(STATE_DIM).to(DEVICE)
    target_actor = Actor(STATE_DIM).to(DEVICE)
    target_actor.load_state_dict(actor.state_dict())

    critic = Critic(STATE_DIM, ACTION_DIM).to(DEVICE)
    target_critic = Critic(STATE_DIM, ACTION_DIM).to(DEVICE)
    target_critic.load_state_dict(critic.state_dict())

    actor_optimizer = optim.Adam(actor.parameters(), lr=ACTOR_LR)
    critic_optimizer = optim.Adam(critic.parameters(), lr=CRITIC_LR)

    buffer = ReplayBuffer(BUFFER_SIZE)
    noise = OUNoise()

    for ep in range(episodes):
        # Anneal OU noise sigma over training, same spirit as DQN's epsilon decay
        frac = min(1.0, ep / OU_SIGMA_DECAY_EPISODES)
        noise.sigma = OU_SIGMA_START + frac * (OU_SIGMA_END - OU_SIGMA_START)
        noise.reset()

        state = env.reset()
        ep_reward = 0.0

        for _ in range(env.episode_length):
            with torch.no_grad():
                s_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                action = actor(s_tensor).item()

            action = float(np.clip(action + noise.sample(), 0.0, MAX_ORDER_QTY))

            next_state, reward, done, _ = env.step(action)
            buffer.push(state, [action], reward, next_state, done)
            state = next_state
            ep_reward += reward

            if len(buffer) >= BATCH_SIZE:
                s, a, r, s2, d = buffer.sample(BATCH_SIZE)
                s = torch.tensor(s, dtype=torch.float32, device=DEVICE)
                a = torch.tensor(a, dtype=torch.float32, device=DEVICE)
                r = torch.tensor(r, dtype=torch.float32, device=DEVICE).unsqueeze(1)
                s2 = torch.tensor(s2, dtype=torch.float32, device=DEVICE)
                d = torch.tensor(d, dtype=torch.float32, device=DEVICE).unsqueeze(1)

                # ---- Critic update ----
                with torch.no_grad():
                    next_actions = target_actor(s2)
                    target_q = target_critic(s2, next_actions)
                    y = r + GAMMA * target_q * (1 - d)

                current_q = critic(s, a)
                critic_loss = nn.functional.mse_loss(current_q, y)

                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                # ---- Actor update ----
                actor_loss = -critic(s, actor(s)).mean()

                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                # ---- Polyak (soft) target updates, every step (not periodic hard sync) ----
                soft_update(target_actor, actor, TAU)
                soft_update(target_critic, critic, TAU)

            if done:
                break

        if ep % 200 == 0:
            print(f"episode {ep:4d} | OU sigma {noise.sigma:5.2f} | episode reward {ep_reward:.1f}")

    return actor


# ----------------------------------------------------------------------
# 5. DETERMINISTIC EVALUATION
# ----------------------------------------------------------------------
def evaluate(actor, demand_series, start_idx, end_idx, label, log_path):
    n_days = end_idx - start_idx
    env = InventoryEnv(demand_series, episode_length=n_days,
                       random_start=False, end_idx=end_idx)
    state = env.reset(start_idx=start_idx, start_stock=START_STOCK)
    actor.eval()

    log_rows = []
    total_reward = 0.0
    done = False
    while not done:
        with torch.no_grad():
            obs = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            order_qty = actor(obs).item()
        state, reward, done, info = env.step(order_qty)
        total_reward += reward
        log_rows.append(info)

    log = pd.DataFrame(log_rows)
    total_demand = log["demand"].sum()
    fill_rate = 100.0 * (1.0 - log["shortfall"].sum() / max(total_demand, 1e-6))
    summary = {
        "total_cost": log["total_cost"].sum(),
        "cost_per_day": log["total_cost"].mean(),
        "holding_cost": log["holding_cost"].sum(),
        "stockout_cost": log["stockout_cost"].sum(),
        "ordering_cost": log["ordering_cost"].sum(),
        "orders_placed": int((log["ordering_cost"] > 0).sum()),
        "total_units_ordered": log["order_qty"].sum(),
        "stockout_rate_pct": 100.0 * (log["shortfall"] > 0).mean(),
        "fill_rate_pct": fill_rate,
        "total_reward": total_reward,
    }

    log.to_csv(log_path, index=False)
    print(f"\n--- RESULTS: {label}, DDPG ({n_days} days) ---")
    print(f"Total cost:        {summary['total_cost']:,.2f}")
    print(f"Cost per day:      {summary['cost_per_day']:,.4f}")
    print(f"  - Holding cost:  {summary['holding_cost']:,.2f}")
    print(f"  - Stockout cost: {summary['stockout_cost']:,.2f}")
    print(f"  - Ordering cost: {summary['ordering_cost']:,.2f}  ({summary['orders_placed']} orders)")
    print(f"Total units ordered: {summary['total_units_ordered']:,.2f}")
    print(f"Stockout rate:     {summary['stockout_rate_pct']:.3f}%")
    print(f"Fill rate:         {summary['fill_rate_pct']:.3f}%")
    print(f"Total reward:      {summary['total_reward']:.2f}")
    print(f"Day-by-day log saved to {log_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the DDPG inventory policy")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--csv", default=TRAIN_CSV, help="Path to raw Favorita train.csv")
    data.add_argument("--demand", help="Path to the daily demand CSV prepared for SAC")
    parser.add_argument("--episodes", type=int, default=EPISODES, help="Training episodes")
    parser.add_argument("--save", default="ddpg_actor_store2_item261052.pt", help="Actor checkpoint")
    parser.add_argument("--log_all", default="log_2_fast_item_DDPG_ALL.csv", help="All-days log")
    parser.add_argument("--log_test", default="log_2_fast_item_DDPG_TEST.csv", help="Held-out log")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    try:
        if args.demand is None:
            demand_series, dates = load_demand_series(args.csv, STORE_NBR, ITEM_NBR)
        else:
            demand_series, dates = load_prepared_demand(args.demand)
    except ValueError as exc:
        parser.error(str(exc))

    n_days = len(demand_series)
    split_idx = int(dates.searchsorted(pd.Timestamp(SPLIT_DATE)))
    if not 0 < split_idx < n_days:
        parser.error(f"Demand data must include days before and on or after {SPLIT_DATE}.")

    print(f"Train: days 0..{split_idx - 1} (before {SPLIT_DATE}) | "
          f"Test: days {split_idx}..{n_days - 1} ({n_days - split_idx} days)")
    actor = train_ddpg(demand_series, split_idx, args.episodes)
    evaluate(actor, demand_series, 0, n_days, "ALL DAYS", args.log_all)
    evaluate(actor, demand_series, split_idx, n_days, "TEST", args.log_test)

    torch.save({
        "state_dict": actor.state_dict(),
        "max_stock": MAX_STOCK,
        "max_order_qty": MAX_ORDER_QTY,
    }, args.save)
    print(f"\nSaved trained actor to {args.save}")


if __name__ == "__main__":
    main()
