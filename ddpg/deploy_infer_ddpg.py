"""
Deploy the trained DDPG actor - get today's order recommendation
====================================================================
Same shape as deploy_infer.py (DQN's deploy script), so both policies
can be swapped in a downstream comparison harness. Run this once a day
after you know:
  - how much stock you have on hand right now
  - what demand looked like over the last ~7 days

It loads the actor weights saved by ddpg_inventory.py and outputs a
single number: how many units to order today, rounded to the nearest
integer since actual orders are whole units. No retraining happens
here - training is a separate, occasional step.

Usage:
    python deploy_infer_ddpg.py --stock 42 --recent_demand 38,30,27,41,42,15,20
"""

import argparse
import numpy as np
import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, state_dim, max_order_qty):
        super().__init__()
        self.max_order_qty = max_order_qty
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh(),
        )

    def forward(self, x):
        tanh_out = self.net(x)
        return (tanh_out + 1.0) / 2.0 * self.max_order_qty


def load_policy(model_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    max_stock = checkpoint["max_stock"]
    max_order_qty = checkpoint["max_order_qty"]
    actor = Actor(state_dim=3, max_order_qty=max_order_qty)
    actor.load_state_dict(checkpoint["state_dict"])
    actor.eval()
    return actor, max_stock, max_order_qty


def recommend_order(actor, max_stock, current_stock, recent_demand):
    """
    current_stock : units on hand right now (before today's order)
    recent_demand : list of the last 7 (or more) days of actual demand,
                    most-recent LAST, e.g. [38,30,27,41,42,15,20]
    """
    recent_demand = np.asarray(recent_demand, dtype=np.float32)
    avg7 = float(recent_demand[-7:].mean()) if len(recent_demand) else 0.0
    avg3 = float(recent_demand[-3:].mean()) if len(recent_demand) else 0.0

    state = np.array([
        current_stock / max_stock,
        avg7 / 60.0,
        avg3 / 60.0,
    ], dtype=np.float32)

    with torch.no_grad():
        raw_qty = actor(torch.tensor(state).unsqueeze(0)).item()

    return round(raw_qty)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ddpg_actor_store2_item261052.pt")
    parser.add_argument("--stock", type=float, required=True,
                         help="units currently on hand")
    parser.add_argument("--recent_demand", type=str, required=True,
                         help="comma-separated last 7+ days of demand, most recent last")
    args = parser.parse_args()

    demand_list = [float(x) for x in args.recent_demand.split(",")]

    actor, max_stock, max_order_qty = load_policy(args.model)
    order_qty = recommend_order(actor, max_stock, args.stock, demand_list)

    print(f"Current stock: {args.stock}")
    print(f"Recent demand: {demand_list}")
    print(f"--> Recommended order quantity for today: {order_qty} units")
