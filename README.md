# Warehouse-Optimization
AI-Driven Autonomous Inventory Allocation and Warehouse Optimization for E-Commerce Using Reinforcement Learning and Digital Twin Simulation

## Algorithms

| Folder | Entry points |
| --- | --- |
| [DQN](dqn/) | [Train and evaluate](dqn/dqn_inventory.py) |
| [SAC](sac/) | [Prepare demand data](sac/01_prepare_data.py) and [train and evaluate](sac/02_train_sac.py) |
| [DDPG](ddpg/) | [Train and evaluate](ddpg/ddpg_inventory.py) and [run inference](ddpg/deploy_infer_ddpg.py) |

### DDPG

Install the dependencies from the repository root.

```sh
python -m pip install numpy pandas torch
```

Train on the raw Corporacion Favorita CSV for store 2, item 261052, or use the
same prepared demand CSV as SAC.

```sh
python ddpg/ddpg_inventory.py --csv path/to/train.csv
python ddpg/ddpg_inventory.py --demand path/to/sac_sku_demand.csv
```

DDPG trains on dates before 2017-01-01. It reports costs, units received,
stockout rate, fill rate, and reward for all days and for the held-out period
starting on 2017-01-01. Each evaluation starts with 100 units. The simulator
charges 0.5 per unit held, 3 per unit short, and 20 plus 0.1 per unit for
replenishments of at least one unit received.

Training writes `log_2_fast_item_DDPG_ALL.csv`,
`log_2_fast_item_DDPG_TEST.csv`, and a new actor checkpoint to the current
working directory. Run inference with the newly trained checkpoint.

```sh
python ddpg/deploy_infer_ddpg.py --model ddpg_actor_store2_item261052.pt --stock 42 --recent_demand 38,30,27,41,42,15,20
```

The checkpoint bundled under `ddpg/` predates the ordering fee and held-out
split. Use a newly trained checkpoint to compare DDPG against DQN and SAC.

## (s, S) baselines and PPO

Both folders are self-contained (each has its own `config.py`). If a setting
changes, update `config.py` in **both** `sS_baselines/` and `ppo/`.

Install the dependencies:

    python -m pip install numpy pandas torch gymnasium stable-baselines3

Run the baselines (store 2, item 261052 is the fast item; store 25, item 103665 is the slow item):

    cd sS_baselines
    python baseline_1_bread_slow_item.py
    python baseline_2_fast_item_naive_sS.py
    python baseline_3_fast_item_fair_sS.py
    python baseline_4_fast_item_grid_search.py

Baseline 4 tunes (s, S) on the train period only and reports the best pair
on ALL DAYS and on TEST. Train PPO and compare it against that (s, S):

    cd ppo
    python train_ppo.py

Set `DATA_FOLDER` in `config.py` to the folder containing `train.csv`.
The first run caches the filtered demand series in `cache/`.

Settings (same as DQN, SAC and DDPG): holding cost 0.5 per unit per day,
stockout cost 3 per unit, ordering cost 20 + 0.1 per unit received,
start stock 100, max stock 300, max order 300, train before 2017-01-01 and
test from 2017-01-01 onwards.