"""
baseline_3_fast_item_fair_sS.py

(s,S) on the FAST item with values sized by hand for ~20-40 units/day.
Reported on ALL days (full history) and on the TEST period alone.
These values are hand-picked, not tuned on the data, so the full-history
number is a fair measure for this script.
"""

from config import FAST_ITEM
from data_utils import load_all
from sS_policy import run_s_S_policy, print_result

s, S = 40, 150

if __name__ == "__main__":
    full, train, test = load_all(*FAST_ITEM)

    r_full = run_s_S_policy(full, s, S, keep_log=True)
    r_test = run_s_S_policy(test, s, S)
    print_result(f"FAST ITEM, hand-tuned (s={s}, S={S}), ALL DAYS", r_full)
    print_result(f"FAST ITEM, hand-tuned (s={s}, S={S}), TEST period only", r_test)

    r_full["log"].to_csv("log_3_fast_item_fair_sS.csv", index=False)
    print("Day-by-day log (all days) saved to log_3_fast_item_fair_sS.csv")
