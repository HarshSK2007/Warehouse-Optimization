"""
Deploy the trained DQN — get today's order recommendation
============================================================
Run this once a day (cron / Task Scheduler) after you know:
  - how much stock you have on hand right now
  - what demand looked like over the last ~7 days

It loads the weights saved by dqn_inventory.py and outputs a single
number: how many units to order today. No retraining happens here —
training is a separate, occasional step (see "Retraining" below).

Usage:
    python deploy_infer.py --stock 42 --recent_demand 38,30,27,41,42,15,20
"""

import argparse
import numpy as np
import torch
import torch.nn as nn

MAX_STOCK = 300  # must match the value used during training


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


def load_policy(model_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    order_actions = checkpoint["order_actions"]
    net = QNet(state_dim=3, n_actions=len(order_actions))
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    return net, order_actions


def recommend_order(net, order_actions, current_stock, recent_demand):
    """
    current_stock  : units on hand right now (before today's order)
    recent_demand  : list of the last 7 (or more) days of actual demand,
                      most-recent LAST, e.g. [38,30,27,41,42,15,20]
    """
    recent_demand = np.asarray(recent_demand, dtype=np.float32)
    avg7 = float(recent_demand[-7:].mean()) if len(recent_demand) else 0.0
    avg3 = float(recent_demand[-3:].mean()) if len(recent_demand) else 0.0

    state = np.array([
        current_stock / MAX_STOCK,
        avg7 / 60.0,
        avg3 / 60.0,
    ], dtype=np.float32)

    with torch.no_grad():
        q = net(torch.tensor(state).unsqueeze(0))
        action_idx = int(q.argmax(dim=1).item())

    return order_actions[action_idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dqn_policy_store2_item261052.pt")
    parser.add_argument("--stock", type=float, required=True,
                         help="units currently on hand")
    parser.add_argument("--recent_demand", type=str, required=True,
                         help="comma-separated last 7+ days of demand, most recent last")
    args = parser.parse_args()

    demand_list = [float(x) for x in args.recent_demand.split(",")]

    net, order_actions = load_policy(args.model)
    order_qty = recommend_order(net, order_actions, args.stock, demand_list)

    print(f"Current stock: {args.stock}")
    print(f"Recent demand: {demand_list}")
    print(f"--> Recommended order quantity for today: {order_qty} units")
