# Hazard-Aware Rover Path Planning with Deep RL

**AE 696, Reinforcement Learning with AI Applications in Engineering**, San Diego State University, Fall 2026
**Team:** Brendan Uribe, David Shaker

This branch has only the code needed to reproduce the results in the final report:
- Double DQN and PPO trained on random lunar terrain maps and tested on unseen maps.
- Tabular Q-learning and SARSA on one fixed map.
- A random-policy baseline.
- All of it across map sizes 4×4 to 10×10.

## Contents

| Path | Purpose |
|---|---|
| `rover/env.py` | Gymnasium environment: terrain, stochastic slip, battery, charger, rewards |
| `rover/mapgen.py` | Random map generator with a feasibility check |
| `rover/dqn.py`, `rover/ppo.py`, `rover/qlearn.py` | Double DQN, PPO, tabular Q-learning/SARSA |
| `rover/evaluate.py` | Greedy evaluation on unseen maps |
| `rover/viz.py` | Map drawing used by the figures |
| `scripts/train_dqn.py`, `train_ppo.py`, `train_qlearn.py` | Train and evaluate one run (called by the sweep) |
| `scripts/sweep.py` | Runs every configuration × map size × seed, the random baseline, and the summaries |
| `scripts/report.py` | Figures and the results table from a finished sweep |
| `tests/` | Unit tests |

## Setup

Python 3.10 or newer, CPU only. The results were produced with Python 3.12.0 and PyTorch 2.14.1 (CPU).

```
pip install -r requirements.txt
pip install -e .
pytest
```

## Quick check (a few minutes)

This runs a tiny version of the full pipeline to confirm that everything works:

```
python scripts/sweep.py --algo all --n-configs 2 --sizes 4 --seeds 0 --ppo-steps 40000 --dqn-steps 40000 --q-episodes 500 --jobs 6 --out smoke
python scripts/report.py --sweep smoke --no-gif
```

## Reproduce the full results

```
python scripts/sweep.py --algo all --n-configs 20 --sizes 4 5 6 8 10 --budget-mult 8:2 10:4 --seeds 0 1 2 --jobs 12 --out results
python scripts/report.py --sweep results
```

**What it runs:**
- 3 method families × 20 hyperparameter configurations × 5 map sizes × 3 seeds = 900 training runs.
- Configuration 0 of each family is the default. The other 19 are sampled with `--sweep-seed 0`, which gives the same configurations used in the report.
- DQN and PPO each get 2M environment steps (4M at 8×8, 8M at 10×10).
- Every run is evaluated 20 times. Each evaluation covers the same 10 unseen maps × 20 greedy episodes.

**Compute:**
- With 12 runs in parallel on a 16-thread CPU, the full sweep takes about 2.5–3 days. Almost all of that time is DQN.
- One 10×10 DQN run takes about 6 hours.
- Each run uses one CPU thread, so set `--jobs` to about the number of CPU threads you have.
- Don't set `--timeout-min`, because it would kill the long 10×10 runs.

**Pausing and resuming:**
- Create an empty file `results/STOP`. Running jobs finish, then the sweep exits.
- Delete the file and run the same command again. Finished runs are skipped.

**Outputs, all in `results/`:**
- `summary.csv` / `summary.json`: one row per configuration and map size, averaged over seeds, plus per-seed numbers.
- `boundary.csv`: random policy, default and best configuration per method and map size.
- `marginals.csv`: mean success for each hyperparameter value.
- `report/`: learning curves, success vs. map size, outcome breakdown, trajectory maps, and `results_table.md`.

The reported success rate for a run is the mean of its last 3 evaluations, then averaged over the 3 seeds.

**Matching numbers:** seeds are fixed, but numbers can differ slightly with other PyTorch/NumPy versions or hardware.

## Environment summary

| Setting | Value |
|---|---|
| Map | n × n, start (0,0), goal (n−1,n−1), one charger; cells 71% normal, 15% gravel, 8% boulder, 6% crater |
| Actions | North, South, East, West |
| Slip | Moving onto gravel slips to a perpendicular cell with probability 0.30 |
| Battery | Starts at 15, max 20; −1 per move, −3 on a slip, refilled at the charger |
| Reward | −1 per step, −15 boulder hit, +100 goal, −100 crater, −100 empty battery |
| Episode end | Goal, crater, empty battery, or 100 steps |
| Observation | One-hot terrain (6 layers) + one-hot rover position + battery/20, length 7n²+1 |
