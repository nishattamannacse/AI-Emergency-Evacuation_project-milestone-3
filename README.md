# AI-Based Intelligent Emergency Evacuation and Route Planning Using Search and Reinforcement Learning

**Student:** Nishat Tamanna (individual project)  
**Course:** CSCI 6660 — Artificial Intelligence, University of New Haven

## Problem and objectives
Predefined evacuation routes may become unusable when a corridor is blocked or hazardous. This small educational Python prototype compares classical search and sequential decision-making methods on four synthetic 7×8 building layouts. A completed project produces valid routes, stochastic evacuation policies, numerical comparisons, and figures. This is not a game or a real-world certified emergency system.

## Installation and usage
Tested with Python 3.13.5, NumPy and Matplotlib (see exact dependency versions in `requirements.txt`). Python 3.13 is recommended. Download or clone the repository, open a terminal in its root, and run:

```sh
python -m venv .venv
```

Activate it on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
Or on Windows Command Prompt:
```cmd
.venv\Scripts\activate.bat
```
Or on macOS/Linux:
```sh
source .venv/bin/activate
```
Then:
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
```
The default run trains Q-learning for 6,000 episodes per layout and evaluates each stochastic policy on 200 trials. To reproduce the settings explicitly:
```sh
python main.py --episodes 6000 --trials 200 --seed 42 --out results
```
For a quick smoke test (not the reported experiment):
```sh
python main.py --episodes 200 --trials 10 --out quick_results
```
View the printed table and open the generated PNG files and CSVs in `results/`. No network access is required after dependencies are installed.

## Implementation
| File | Purpose |
|---|---|
| `environment.py` | Synthetic building layouts, actions, costs, transition model and sampling |
| `algorithms/search.py` | BFS (FIFO), UCS (priority by accumulated cost), A* (cost plus Manhattan heuristic) |
| `algorithms/learning.py` | Bellman value iteration and tabular epsilon-greedy Q-learning |
| `evaluation.py` | Controlled experiments, separate held-out rollouts, metrics and CSV export |
| `visualization.py` | Route diagrams, cost comparison and learning curves |
| `main.py` | Command-line entry point |
| `tests/test_algorithms.py` | Six automated correctness and reproducibility tests |

### Environment and methods
Each state is a traversable grid coordinate. `S` is the start, `E` an absorbing exit, `#` a wall, `H` a hazardous cell, and `.` an open cell. Four actions move north/east/south/west. Attempting to enter a wall or leave the map keeps the state unchanged. Each attempted move costs 1 plus 5 if the resulting cell is hazardous. Reward is the negative movement cost; no extra exit reward is necessary because reaching an exit ends further cost. Costs and rewards are synthetic units, not actual evacuation times or injury probabilities.

BFS minimizes steps, not risk, and is the baseline. UCS minimizes accumulated cost. A* uses `f=g+h`, where `h` is minimum Manhattan distance to any exit, a lower bound because each step costs at least 1. Search assumes deterministic movement. Value Iteration uses the known stochastic model: intended action 80%, each perpendicular action 10%. Its Bellman update is `V(s)=max_a sum_t P(t|s,a)[R(s,a,t)+gamma*V(t)]`; discount 0.95, stopping residual < 1e-8. Exits have zero continuation value. Q-learning samples transitions without reading the transition probability table; update `Q(s,a) += alpha*(r + gamma*max Q(s',a') - Q(s,a))`, with zero continuation at exits. Epsilon decays from 1 to 0.05; the visit-dependent learning rate is `max(0.05, 0.6/sqrt(1+visits/200))`. Each training episode uses a random non-exit start, ends at an exit or after 200 moves, and learns separately for each layout. Greedy policies are evaluated from S using seeds 100042–100241, disjoint from the training RNG. Both methods use the same slip probabilities, reward and trial seeds. Policy quality can depend on the modeled uncertainty: a policy trained with slip may not work if slip is removed.

## Evaluation protocol and measured results (seed 42 baseline)
Four predefined layouts: normal, blocked, hazards, multiple exits. Deterministic search is run once per layout (12 routes). The two stochastic policies are each evaluated on 200 held-out trials per layout (1,600 total). Reported costs and path lengths include unsuccessful trials if any. Success means reaching any exit within 200 moves for stochastic rollouts; hazard exposure counts steps ending in H, including repeated occupancy. Expanded states include the goal pop. Timings measure planning/training separately from rollout, are one-run wall-clock observations, and vary by machine. They are not physical evacuation times. Search and stochastic policies are **not** directly ranked across different transition conditions.

| Scenario | Algorithm | Success | Moves | Cost | Hazard exposure | Plan/train ms | Rollout ms | Expanded |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| normal | BFS | 100% | 13.000 | 13.000 | 0.000 | 0.131 | — | 52 |
| normal | UCS | 100% | 13.000 | 13.000 | 0.000 | 0.199 | — | 52 |
| normal | A* | 100% | 13.000 | 13.000 | 0.000 | 0.450 | — | 52 |
| normal | Value Iteration | 100% | 15.780 | 15.780 | 0.000 | 5.486 | 0.032 | — |
| normal | Q-Learning | 100% | 15.855 | 15.855 | 0.000 | 798.839 | 0.025 | — |
| blocked | BFS | 100% | 13.000 | 13.000 | 0.000 | 0.124 | — | 49 |
| blocked | UCS | 100% | 13.000 | 13.000 | 0.000 | 0.116 | — | 49 |
| blocked | A* | 100% | 13.000 | 13.000 | 0.000 | 0.319 | — | 38 |
| blocked | Value Iteration | 100% | 16.715 | 16.715 | 0.000 | 5.256 | 0.033 | — |
| blocked | Q-Learning | 100% | 16.815 | 16.815 | 0.000 | 853.241 | 0.029 | — |
| hazards | BFS | 100% | 13.000 | 73.000 | 12.000 | 0.104 | — | 48 |
| hazards | UCS | 100% | 13.000 | 23.000 | 2.000 | 0.191 | — | 47 |
| hazards | A* | 100% | 13.000 | 23.000 | 2.000 | 0.328 | — | 39 |
| hazards | Value Iteration | 100% | 26.970 | 42.595 | 3.125 | 15.257 | 0.034 | — |
| hazards | Q-Learning | 100% | 39.560 | 55.085 | 3.105 | 1111.135 | 0.041 | — |
| multiple_exits | BFS | 100% | 6.000 | 31.000 | 5.000 | 0.057 | — | 16 |
| multiple_exits | UCS | 100% | 8.000 | 8.000 | 0.000 | 0.058 | — | 19 |
| multiple_exits | A* | 100% | 8.000 | 8.000 | 0.000 | 0.308 | — | 9 |
| multiple_exits | Value Iteration | 100% | 12.520 | 13.645 | 0.225 | 5.285 | 0.022 | — |
| multiple_exits | Q-Learning | 100% | 13.770 | 14.520 | 0.150 | 536.886 | 0.027 | — |

### Interpretation
- All 12 deterministic routes succeeded; both stochastic policies reached an exit in all 800 evaluation trials each (observed, not guaranteed success).
- Hazard layout: BFS cost 73 with 12 hazardous steps; UCS and A* cost 23 with 2 hazardous steps (68.5% cost reduction). The routes have equal length, so cost-aware search improves risk without extra distance here.
- Multiple exits: BFS chooses a 6-move route costing 31; UCS/A* choose an 8-move route costing 8 with zero exposure. Shortest is not necessarily safest under this model.
- A* matched UCS cost in all four layouts; it expanded fewer states in three, tied in normal. It was not faster in this tiny implementation; heuristic overhead matters.
- Hazard layout with uncertainty: Value Iteration mean cost 42.595 versus Q-learning 55.085. Q-learning had slightly lower mean exposure (3.105 versus 3.125) but took more moves. It learns from sampled experience and incurs training overhead; Value Iteration needs the transition model.
- Q-learning's mean training return over the first and last 200 episodes improved in every layout. For hazards, it improved from -475.225 to -25.970. The curve reflects changing exploration and random starts; this is evidence of learning progress, not proof of convergence to an optimal policy.

![Hazard routes](results/hazards_routes.png)
![Cost comparison](results/comparison.png)
![Learning progress](results/learning.png)

Raw measurements: [comparison.csv](results/comparison.csv), [stochastic trials](results/stochastic_trials.csv), [training history](results/q_learning_history.csv), and [test log](results/tests.txt). Individual route images and Bellman residual histories are also included.

## Robustness evaluation: three seeds
Repeat the experiment without overwriting the original results:
```sh
python main.py --episodes 6000 --trials 200 --seed 123 --out results_seed123
python main.py --episodes 6000 --trials 200 --seed 456 --out results_seed456
```
The three runs contain 72,000 Q-learning training episodes and 4,800 held-out stochastic rollouts, all successful. Deterministic search results were identical across seeds. The following means and sample standard deviations (SD) are computed from the three per-seed mean costs, not individual trials.

| Scenario | Value Iteration mean ± SD | Q-learning mean ± SD |
|---|---:|---:|
| normal | 15.740 ± 0.038 | 15.905 ± 0.142 |
| blocked | 16.633 ± 0.173 | 16.977 ± 0.193 |
| hazards | 42.592 ± 0.825 | 51.030 ± 7.267 |
| multiple_exits | 13.535 ± 0.124 | 14.120 ± 0.354 |

Value Iteration had lower mean cost in all four layouts overall, but Q-learning achieved lower mean cost in the hazards layout for seed 456 (42.640 vs 43.415). Three seeds do not establish statistical significance. See [all runs](results/all_seeds.csv) and [aggregate results](results/three_seed_summary.csv). The baseline timing table above records the original environment, not Windows timings; machine-specific timings are in the uploaded CSVs.

## Limitations and future work
Only four small static synthetic layouts and one simulated person; no smoke propagation, congestion, real building maps, accessibility constraints, or live sensors. Hazard weights and slip are assumed, not calibrated. Q-learning uses three training seeds and a finite budget; observed success on familiar maps is not generalization or a safety guarantee. Runtime is machine dependent. Future work: more training seeds, sensitivity to hazard cost/slip, changing hazards, larger maps and multi-agent models. Real evacuation decisions must follow official safety procedures.

## Presentation and Demo

- [Final PDF Presentation](presentation/project_milestone_3_nishat_tamanna.pdf)
- [YouTube Video Demonstration](https://youtu.be/UyUP-aJBDZw)

The video demonstrates the project objectives, AI techniques, system architecture, working Python implementation, automated testing, experimental results, baseline comparisons, and project limitations.

## Credits and references
Synthetic layouts were defined for this project; no external datasets. The code, slides, draft narration and documentation were prepared with assistance from OpenAI ChatGPT; review and adapt them and follow the course AI-use rules. Python standard library, NumPy and Matplotlib are external libraries. The implementation is based on standard textbook algorithms; no third-party source code was copied.

[1] S. J. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson, 2021.

[2] D. L. Poole and A. K. Mackworth, *Artificial Intelligence: Foundations of Computational Agents*, 3rd ed., Cambridge University Press, 2023.

[3] C. Szepesvári, *Algorithms for Reinforcement Learning*, Morgan & Claypool, 2010.
