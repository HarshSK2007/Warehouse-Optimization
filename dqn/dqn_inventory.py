"""
DQN Inventory Policy — Corporacion Favorita (Store 2, Item 261052)
====================================================================
Learns an ordering policy with Deep Q-Learning.

Group-wide settings (everyone must use these exactly):
  - Holding cost:   0.5 per unit per day (charged on stock AFTER demand,
                    BEFORE that day's order arrives)
  - Stockout cost:  3.0 per missing unit
  - Ordering cost:  K + c * q for every order of q >= 1 units actually
                    received (K = 20 fixed fee, c = 0.1 per unit);
                    no cost on days with no order
  - Starting stock: 100, max stock: 300
  - Demand:         rounded to whole units, negatives set to 0
  - Train on days before 2017-01-01, test on 2017-01-01 onwards
  - Report total cost, cost per day, and the holding / stockout /
    ordering breakdown for ALL DAYS and TEST

Install once:  pip install torch pandas numpy
"""

import numpy as np
import pandas as pd
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------
TRAIN_CSV      = "train.csv"
STORE_NBR      = 2
ITEM_NBR       = 261052

HOLDING_COST_PER_UNIT  = 0.5
STOCKOUT_COST_PER_UNIT = 3.0
ORDERING_COST          = 20.0    # K: fixed fee per order (only if >= 1 unit received)
ORDER_COST_PER_UNIT    = 0.1     # c: extra cost per unit ordered  -> order cost = K + c*q

SPLIT_DATE     = "2017-01-01"    # train: before this date, test: this date onwards
START_STOCK    = 100

ORDER_ACTIONS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100,110, 120, 130, 140, 150, 160, 
                170, 180, 190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300]
MAX_STOCK      = 300

EPISODES        = 6000
EPISODE_LENGTH  = 180
GAMMA           = 0.99
LR              = 1e-3
BATCH_SIZE      = 64
BUFFER_SIZE     = 20000
EPS_START       = 1.0
EPS_END         = 0.05
EPS_DECAY_STEPS = 4500
TARGET_SYNC_EVERY = 20

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# 1. LOAD & FILTER THE DATA (chunked, because train.csv is ~125M rows)
# ----------------------------------------------------------------------
def load_demand_series(path, store_nbr, item_nbr, chunksize=500_000):
    chunks = []
    for i, chunk in enumerate(pd.read_csv(
            path,
            usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
            dtype={"store_nbr": "int32", "item_nbr": "int32", "unit_sales": "float32"},
            chunksize=chunksize)):
        if i % 50 == 0:
            print(f"scanning chunk {i} ({i * chunksize:,} rows so far)...")
        filtered = chunk[(chunk.store_nbr == store_nbr) & (chunk.item_nbr == item_nbr)]
        if not filtered.empty:
            chunks.append(filtered)

    df = pd.concat(chunks, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Returns are negative unit_sales -> floor at 0, then round to whole units
    df["unit_sales"] = df["unit_sales"].clip(lower=0).round()

    print(f"Found {len(df)} raw rows of sales data "
          f"({df['date'].min().date()} to {df['date'].max().date()}).")

    # Reindex to a continuous daily calendar, zero-filling days with no sale
    df = df.set_index("date")
    full_calendar = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_calendar)
    df["unit_sales"] = df["unit_sales"].fillna(0.0)

    print(f"Reindexed to {len(df)} calendar days "
          f"({full_calendar.min().date()} to {full_calendar.max().date()}).")

    demand = df["unit_sales"].to_numpy(dtype=np.float32)
    return demand, full_calendar


# ----------------------------------------------------------------------
# 2. INVENTORY ENVIRONMENT
#    stock_after_demand = max(stock - demand, 0)
#    stock_after_order  = min(stock_after_demand + order_qty, MAX_STOCK)
#    cost = holding(stock_after_demand) + stockout + ordering (if ordered)
# ----------------------------------------------------------------------
class InventoryEnv:
    def __init__(self, demand_series, episode_length=None, random_start=True, end_idx=None):
        self.demand = demand_series
        self.n = len(demand_series)
        # end_idx: the episode may never run past this index (used to keep
        # training episodes inside the train period)
        self.end_idx = end_idx if end_idx is not None else self.n
        self.episode_length = episode_length or self.end_idx
        self.random_start = random_start

    def reset(self, start_idx=0, start_stock=0):
        if self.random_start:
            hi = max(1, self.end_idx - self.episode_length)
            self.start_idx = np.random.randint(0, hi)
            self.stock = np.random.randint(0, 60)
        else:
            self.start_idx = start_idx
            self.stock = start_stock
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
            self.stock / MAX_STOCK,
            avg7 / 60.0,
            avg3 / 60.0,
        ], dtype=np.float32)

    def step(self, order_qty):
        idx = self.start_idx + self.t
        d = float(self.demand[idx]) if idx < self.n else 0.0

        stock_after_demand = max(self.stock - d, 0)
        shortfall = max(d - self.stock, 0)
        stock_after_order = min(stock_after_demand + order_qty, MAX_STOCK)

        # Units actually received (orders beyond MAX_STOCK are clipped).
        # Ordering cost = K + c*q, only if at least 1 unit is received.
        effective_order = stock_after_order - stock_after_demand
        if effective_order >= 1:
            ordering_cost = ORDERING_COST + ORDER_COST_PER_UNIT * effective_order
        else:
            ordering_cost = 0.0

        holding_cost = HOLDING_COST_PER_UNIT * stock_after_demand
        stockout_cost = STOCKOUT_COST_PER_UNIT * shortfall
        cost = holding_cost + stockout_cost + ordering_cost
        reward = -cost / 100.0

        self.stock = stock_after_order
        self.t += 1
        done = (self.t >= self.episode_length) or (idx + 1 >= self.end_idx)

        info = dict(day=idx, demand=d, stock_after_demand=stock_after_demand,
                    order_qty=effective_order, stock_after_order=stock_after_order,
                    shortfall=shortfall,
                    holding_cost=holding_cost, stockout_cost=stockout_cost,
                    ordering_cost=ordering_cost)
        return self._state(), reward, done, info


# ----------------------------------------------------------------------
# 3. DQN NETWORK + REPLAY BUFFER
# ----------------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, *transition):
        self.buf.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = zip(*batch)
        return (np.array(s), np.array(a), np.array(r, dtype=np.float32),
                np.array(s2), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


# ----------------------------------------------------------------------
# 4. TRAINING LOOP  (train period only: days before SPLIT_DATE)
# ----------------------------------------------------------------------
def train_dqn(demand_series, train_end_idx):
    env = InventoryEnv(demand_series, episode_length=EPISODE_LENGTH,
                       random_start=True, end_idx=train_end_idx)
    state_dim = 3
    n_actions = len(ORDER_ACTIONS)

    policy_net = QNet(state_dim, n_actions).to(DEVICE)
    target_net = QNet(state_dim, n_actions).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE)

    for ep in range(EPISODES):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / EPS_DECAY_STEPS)
        state = env.reset()
        ep_reward = 0.0

        for _ in range(EPISODE_LENGTH):
            if random.random() < eps:
                action_idx = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    q = policy_net(torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0))
                    action_idx = int(q.argmax(dim=1).item())

            order_qty = ORDER_ACTIONS[action_idx]
            next_state, reward, done, _ = env.step(order_qty)
            buffer.push(state, action_idx, reward, next_state, done)
            state = next_state
            ep_reward += reward

            if len(buffer) >= BATCH_SIZE:
                s, a, r, s2, d = buffer.sample(BATCH_SIZE)
                s = torch.tensor(s, dtype=torch.float32, device=DEVICE)
                a = torch.tensor(a, dtype=torch.int64, device=DEVICE).unsqueeze(1)
                r = torch.tensor(r, dtype=torch.float32, device=DEVICE)
                s2 = torch.tensor(s2, dtype=torch.float32, device=DEVICE)
                d = torch.tensor(d, dtype=torch.float32, device=DEVICE)

                q_vals = policy_net(s).gather(1, a).squeeze(1)
                with torch.no_grad():
                    next_q = target_net(s2).max(dim=1)[0]
                    target = r + GAMMA * next_q * (1 - d)

                loss = nn.functional.mse_loss(q_vals, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        if ep % TARGET_SYNC_EVERY == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if ep % 200 == 0:
            print(f"episode {ep:4d} | epsilon {eps:.3f} | episode reward {ep_reward:.1f}")

    return policy_net


# ----------------------------------------------------------------------
# 5. GREEDY EVALUATION on a segment [start_idx, end_idx) of the series
# ----------------------------------------------------------------------
def evaluate(policy_net, demand_series, start_idx, end_idx, label, log_path):
    n_days = end_idx - start_idx
    env = InventoryEnv(demand_series, episode_length=n_days,
                       random_start=False, end_idx=end_idx)
    state = env.reset(start_idx=start_idx, start_stock=START_STOCK)

    log_rows = []
    total_holding = total_stockout = total_ordering = 0.0
    total_ordered = 0
    n_orders = 0

    done = False
    while not done:
        with torch.no_grad():
            q = policy_net(torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0))
            action_idx = int(q.argmax(dim=1).item())
        order_qty = ORDER_ACTIONS[action_idx]

        state, reward, done, info = env.step(order_qty)

        total_holding += info["holding_cost"]
        total_stockout += info["stockout_cost"]
        total_ordering += info["ordering_cost"]
        total_ordered += info["order_qty"]
        n_orders += int(info["ordering_cost"] > 0)
        log_rows.append(info)

    total_cost = total_holding + total_stockout + total_ordering

    print(f"\n--- RESULTS: {label}, DQN ({n_days} days) ---")
    print(f"Total cost:        {total_cost:,.2f}")
    print(f"Cost per day:      {total_cost / n_days:,.4f}")
    print(f"  - Holding cost:  {total_holding:,.2f}")
    print(f"  - Stockout cost: {total_stockout:,.2f}")
    print(f"  - Ordering cost: {total_ordering:,.2f}  ({n_orders} orders)")
    print(f"Total units ordered: {total_ordered}")

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(log_path, index=False)
    print(f"Day-by-day log saved to {log_path}")

    return total_cost, log_df


# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    demand_series, dates = load_demand_series(TRAIN_CSV, STORE_NBR, ITEM_NBR)
    n = len(demand_series)

    split_idx = int(dates.searchsorted(pd.Timestamp(SPLIT_DATE)))
    print(f"\nTrain: days 0..{split_idx - 1} (before {SPLIT_DATE}) | "
          f"Test: days {split_idx}..{n - 1} ({n - split_idx} days)")

    print("\nTraining (train period only)...")
    policy_net = train_dqn(demand_series, train_end_idx=split_idx)

    evaluate(policy_net, demand_series, 0, n, "ALL DAYS", "log_2_fast_item_DQN_ALL.csv")
    evaluate(policy_net, demand_series, split_idx, n, "TEST", "log_2_fast_item_DQN_TEST.csv")

    MODEL_PATH = "dqn_policy_store2_item261052.pt"
    torch.save({
        "state_dict": policy_net.state_dict(),
        "order_actions": ORDER_ACTIONS,
        "max_stock": MAX_STOCK,
    }, MODEL_PATH)
    print(f"\nSaved trained model to {MODEL_PATH}")
