# Warehouse-Optimization
AI-Driven Autonomous Inventory Allocation and Warehouse Optimization for E-Commerce Using Reinforcement Learning and Digital Twin Simulation

## Algorithms

| Folder | Entry points |
| --- | --- |
| [DQN](dqn/) | [Train and evaluate](dqn/dqn_inventory.py) |
| [SAC](sac/) | [Prepare demand data](sac/01_prepare_data.py) and [train and evaluate](sac/02_train_sac.py) |
| [DDPG](ddpg/) | [Train and evaluate](ddpg/ddpg_inventory.py) and [run inference](ddpg/deploy_infer_ddpg.py) |

### DDPG

From the repository root, install the dependencies and run inference with the included checkpoint.

```sh
python -m pip install numpy pandas torch
python ddpg/deploy_infer_ddpg.py --model ddpg/ddpg_actor_store2_item261052.pt --stock 42 --recent_demand 38,30,27,41,42,15,20
```

To train on the Corporacion Favorita dataset, pass the path to its `train.csv`.

```sh
python ddpg/ddpg_inventory.py --csv path/to/train.csv
```

Training writes a new checkpoint and an evaluation CSV to the current working directory.
