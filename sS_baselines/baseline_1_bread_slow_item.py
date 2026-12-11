"""
baseline_1_bread_slow_item.py

(s,S) on a SLOW-moving item (store 25, item 103665, bread/bakery)
with hand-picked values s=10, S=50.
Reported on ALL days (full history) and on the TEST period alone.
These values are hand-picked, not tuned on the data, so the full-history
number is a fair measure for this script.
"""

from config import SLOW_ITEM
from data_utils import load_all
from sS_policy import run_s_S_policy, print_result

s, S = 10, 50

if __name__ == "__main__":
    full, train, test = load_all(*SLOW_ITEM)

    r_full = run_s_S_policy(full, s, S, keep_log=True)
    r_test = run_s_S_policy(test, s, S)
    print_result(f"SLOW ITEM, hand-picked (s={s}, S={S}), ALL DAYS", r_full)
    print_result(f"SLOW ITEM, hand-picked (s={s}, S={S}), TEST period only", r_test)

    r_full["log"].to_csv("log_1_bread_slow_item.csv", index=False)
    print("Day-by-day log (all days) saved to log_1_bread_slow_item.csv")
