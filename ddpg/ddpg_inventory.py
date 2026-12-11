"""
DDPG Inventory Policy - Corporacion Favorita (Store 2, Item 261052)
====================================================================
Learns a CONTINUOUS ordering policy with DDPG, built directly against
shared_inventory_env.py so it doesn't inherit any of the timing/cost
inconsistencies documented in project_plan_ddpg_inventory.md (section 3).

Per that plan (section 1's framing table): DDPG is the only continuous-
action method in this comparison. PPO is discrete (11-way, steps of 10),
same as DQN just coarser - so this is not "on-policy vs off-policy at
matched action granularity," it's a test of whether relaxing the
discretization helps. Say that explicitly in the writeup.

Install once:  pip install torch pandas numpy

Architecture mirrors dqn_inventory.py / deploy_infer.py (project plan,
section 5.2):
  - Actor:  3 -> 64 -> 64 -> 1, tanh output scaled/shifted into [0, 100]
  - Critic: concat(state, action) -> 64 -> 64 -> 1  (Q-value estimate)
  - Target actor + target critic, Polyak (soft) updates every step
  - Replay buffer: same deque-based structure as DQN's, reused as-is
  - Exploration: Ornstein-Uhlenbeck noise on the actor's output during
    training (better fit than plain Gaussian since demand is
    autocorrelated day-to-day) - replaces DQN's epsilon-greedy
  - Training structure: same episodic setup as DQN (random start index,
    EPISODE_LENGTH=180 bootstrapped windows)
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
    HOLDING_COST_PER_UNIT,
    STOCKOUT_COST_PER_UNIT,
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
def train_ddpg(demand_series):
    env = InventoryEnv(demand_series, episode_length=EPISODE_LENGTH, random_start=True)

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

    for ep in range(EPISODES):
        # Anneal OU noise sigma over training, same spirit as DQN's epsilon decay
        frac = min(1.0, ep / OU_SIGMA_DECAY_EPISODES)
        noise.sigma = OU_SIGMA_START + frac * (OU_SIGMA_END - OU_SIGMA_START)
        noise.reset()

        state = env.reset()
        ep_reward = 0.0

        for _ in range(EPISODE_LENGTH):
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
# 5. GREEDY EVALUATION OVER THE FULL DEMAND SEQUENCE (matches DQN/(s,S) format)
# ----------------------------------------------------------------------
def evaluate(actor, demand_series):
    env = InventoryEnv(demand_series, episode_length=len(demand_series), random_start=False)
    state = env.reset(start_idx=0, start_stock=START_STOCK)

    log_rows = []
    total_holding = 0.0
    total_stockout_cost = 0.0
    total_ordered = 0.0

    done = False
    while not done:
        with torch.no_grad():
            s_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            order_qty = actor(s_tensor).item()  # deterministic, no noise at eval time

        state, reward, done, info = env.step(order_qty)

        total_holding += info["holding_cost"]
        total_stockout_cost += info["stockout_cost"]
        total_ordered += info["order_qty"]

        log_rows.append(info)

    total_cost = total_holding + total_stockout_cost

    print("\n--- RESULTS: FAST ITEM, DDPG ---")
    print(f"Total cost:      {total_cost:,.2f}")
    print(f"  - Holding cost:  {total_holding:,.2f}")
    print(f"  - Stockout cost: {total_stockout_cost:,.2f}")
    print(f"Total units ordered: {total_ordered:,.2f}")

    log_df = pd.DataFrame(log_rows)
    print("\nFirst 10 days of simulation log:")
    print(log_df.head(10).to_string(index=False))

    out_path = "log_2_fast_item_DDPG.csv"
    log_df.to_csv(out_path, index=False)
    print(f"\nFull day-by-day log (all days) saved to {out_path}")

    return total_cost, log_df


# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the DDPG inventory policy")
    parser.add_argument("--csv", default=TRAIN_CSV, help="Path to Favorita train.csv")
    args = parser.parse_args()
    demand_series = load_demand_series(args.csv, STORE_NBR, ITEM_NBR, reindex_calendar=True)

    print(f"\nRunning DDPG policy over {len(demand_series)} days [LEARNED policy]...")
    print("Training...")
    actor = train_ddpg(demand_series)

    evaluate(actor, demand_series)

    # Save the trained actor so future runs can skip retraining (see deploy_infer_ddpg.py)
    MODEL_PATH = "ddpg_actor_store2_item261052.pt"
    torch.save({
        "state_dict": actor.state_dict(),
        "max_stock": MAX_STOCK,
        "max_order_qty": MAX_ORDER_QTY,
    }, MODEL_PATH)
    print(f"\nSaved trained actor to {MODEL_PATH}")
