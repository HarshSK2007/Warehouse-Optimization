"""
baseline_2_fast_item_naive_sS.py

(s,S) on the FAST item (store 2, item 261052) using the SAME s=10, S=50
as the slow item - deliberately untuned, to show why tuning matters.
Reported on ALL days (full history) and on the TEST period alone.
These values are hand-picked, not tuned on the data, so the full-history
number is a fair measure for this script.
"""

from config import FAST_ITEM
from data_utils import load_all
from sS_policy import run_s_S_policy, print_result

s, S = 10, 50

if __name__ == "__main__":
    full, train, test = load_all(*FAST_ITEM)

    r_full = run_s_S_policy(full, s, S, keep_log=True)
    r_test = run_s_S_policy(test, s, S)
    print_result(f"FAST ITEM, naive (s={s}, S={S}), ALL DAYS", r_full)
    print_result(f"FAST ITEM, naive (s={s}, S={S}), TEST period only", r_test)

    r_full["log"].to_csv("log_2_fast_item_naive_sS.csv", index=False)
    print("Day-by-day log (all days) saved to log_2_fast_item_naive_sS.csv")
