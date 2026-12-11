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
