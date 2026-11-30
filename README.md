# Rescue-RL: Autonomous Rescue Agent with Reinforcement Learning

An agent that learns, by trial and error, to rescue victims in a simulated disaster zone: it navigates a 10x10 grid, avoids spreading fire and rubble, manages a limited oxygen tank, and delivers injured victims to an ambulance and non-injured victims to a safe zone.

Built for the Reinforcement Learning Complex Computing Problem (BS AI, Bahria University Islamabad, Fall 2026).

## Status

Design is complete (see [DESIGN.md](DESIGN.md)). 

- [x] Design and specification
- [x] Environment
- [x] Baselines (random, greedy shortest-path)
- [x] Q-learning and SARSA
- [x] Experiments
- [x] Pygame replay viewer
- [x] Report
- [x] Full Game Dashboard (User can choose between Q-learning, SARSA, greedy or random agent)
- [x] Tab in GUI to view comparison graphs and stats

## The problem

The world is a fixed 10x10 map with walls, rubble, a safe zone, an ambulance, 4 victims and 5 starting fire cells. The agent has 30 oxygen, which refills only at the safe zone. Fire spreads randomly and spreads faster farther from the safe zone. Each episode, 2 of the 4 victims are randomly injured. The agent must carry them one at a time to the right drop-off before it runs out of oxygen or walks into fire.

## What this project does

- Custom environment with a Gymnasium-style `reset` / `step` interface, written from scratch.
- Compact egocentric state, so tabular methods can learn it.
- Tabular Q-learning (off-policy) compared with SARSA (on-policy).
- Two non-learning baselines: random agent and greedy shortest-path agent.
- Experiments on hyperparameters, reward shaping, and fire spread rate.
- Interactive Pygame dashboard to switch between Random, Greedy, Q-learning, and SARSA agents and view E1–E4 plots and stats.

## Project structure

```
rescue-rl/
├── README.md
├── DESIGN.md
├── AGENTS.md
├── requirements.txt
├── config.py
├── map.txt
├── src/
│   ├── geometry.py
│   ├── env.py
│   ├── state.py
│   ├── agents.py
│   ├── train.py
│   ├── evaluate.py
│   ├── experiments.py
│   ├── plots.py
│   └── viewer.py
├── tests/
├── results/
└── screenshots/
```

See [DESIGN.md](DESIGN.md) section 12 for what each file does.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/mhk61366-svg/Rescue-Agent-Reinforcement-Learning.git
cd Rescue-Agent-Reinforcement-Learning
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Run all commands from the repository root:

```bash
python -m src.geometry                                            # validate map geometry and Dijkstra costs
python -m src.env                                                 # run environment & fire-spread demo
python -m src.state                                               # inspect 9-int state encoding
python -m src.evaluate                                            # compare random and greedy baselines
python -m src.train --algo qlearning --seed 0 --episodes 2000     # train Q-learning (or --algo sarsa)
python -m src.experiments --exp E1 --smoke                        # smoke-run experiment E1 (or E2, E3, E4, all)
python -m src.experiments --exp E1                                # run full experiment E1 (E1-E4, or all)
python -m src.plots                                               # generate figures from results/*.csv
python -m src.viewer                                              # launch full interactive dashboard (agents, E1-E4 plots & stats)
python -m src.viewer --agent greedy                               # start dashboard on a specific agent (random|greedy|qlearning|sarsa)
python -m src.viewer --qtable results/raw/e1_qlearning_seed0.pkl  # start dashboard with a specific saved Q-table
python -m pytest                                                  # run unit tests
```

## Results

To be added after the experiments are complete.

## Documentation

- [DESIGN.md](DESIGN.md): full specification (environment, state, rewards, agents, experiments).

## Course information

- Course: Reinforcement Learning, BS(AI) 5(A), Fall 2026
- University: Bahria University, Islamabad
- Author: Hamad Khan