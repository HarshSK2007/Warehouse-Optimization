"""
config.py

ONE place for every setting shared by the (s,S) baselines and PPO.
Change a cost here and every script picks it up, so the methods are
always compared under identical assumptions.
"""

# ---- Data ----
DATA_FOLDER = "C:/favourita"      # folder containing Kaggle's train.csv
CACHE_FOLDER = "cache"            # filtered per-item series are saved here

# Items used in the experiments: (store_nbr, item_nbr)
SLOW_ITEM = (25, 103665)          # bread/bakery, ~1-13 units/day
FAST_ITEM = (2, 261052)           # ~20-40+ units/day

# ---- Train / test split (by date, never shuffled) ----
# Everything BEFORE this date is used to tune (s,S) and train PPO.
# Everything FROM this date on is the unseen test period both are scored on.
SPLIT_DATE = "2017-01-01"

# ---- Costs ----
HOLDING_COST_PER_UNIT_PER_DAY = 0.5
STOCKOUT_COST_PER_UNIT = 3.0
# Ordering cost (group formula, same as the DQN code):
#     cost of one order = K + c * q      for q >= 1 units actually received
#     cost on days with no order = 0
# K = fixed fee per order (delivery, admin); c = extra cost per unit.
# q is the units that actually ARRIVE (orders beyond MAX_STOCK are clipped).
FIXED_ORDER_COST = 20.0           # K
ORDER_COST_PER_UNIT = 0.1         # c

# ---- Simulation ----
STARTING_STOCK = 100
MAX_STOCK = 300                   # shelf/storage capacity, applies to BOTH methods
