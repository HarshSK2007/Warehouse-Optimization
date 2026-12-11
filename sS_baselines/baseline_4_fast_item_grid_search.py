"""
baseline_4_fast_item_grid_search.py

The fair (s,S) baseline: search s and S (steps of 5, up to MAX_STOCK)
on the TRAIN period only, then report the winner on:
  - ALL DAYS (full history)  -> includes the days it was tuned on
  - TEST period only         -> unseen data, the fairest comparison
"""

from config import FAST_ITEM, MAX_STOCK
from data_utils import load_all
from sS_policy import grid_search, run_s_S_policy, print_result

if __name__ == "__main__":
    full, train, test = load_all(*FAST_ITEM)

    print("\nGrid search on TRAIN period...")
    results = grid_search(train)
    results.to_csv("log_4_grid_search_train_results.csv", index=False)
    print("Top 10 combinations on train:")
    print(results.head(10).to_string(index=False))

    best_s, best_S = int(results.iloc[0]["s"]), int(results.iloc[0]["S"])
    if best_S >= MAX_STOCK or best_s == 0:
        print("WARNING: best (s,S) is on the edge of the grid - widen the search range.")

    r_full = run_s_S_policy(full, best_s, best_S, keep_log=True)
    r_test = run_s_S_policy(test, best_s, best_S)
    print_result(f"BEST (s={best_s}, S={best_S}), ALL DAYS", r_full)
    print_result(f"BEST (s={best_s}, S={best_S}), TEST period only (unseen)", r_test)

    r_full["log"].to_csv("log_4_best_sS_all_days.csv", index=False)
    print("Day-by-day log (all days) saved to log_4_best_sS_all_days.csv")
