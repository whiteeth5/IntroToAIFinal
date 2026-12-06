# Intro to AI Capstone: Warehouse and Drone Picker (Option 4)

One agent that combines search, CSP, game trees, an MDP, Q-learning and a
Bayes' net with VPI. This README currently covers Partner B's Days 1–2 work
(Component 3: MDP planning); Partner A adds search/CSP/games sections.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the MDP results (fixed, deterministic)

```bash
python -m scripts.run_mdp          # solve, compare VI/PI, export, sensitivity -> results/mdp/
python -m pytest tests -q          # unit tests
```

## Layout

| Path | Owner | What |
|---|---|---|
| `shared/schemas.py` | both | Shared `State`, `Action`, `WorldState`, `Order` schemas; seed convention; bucket mapping |
| `shared/logging_hooks.py` | both | JSON-lines event format the visualization reads |
| `mdp/core.py` | B | Generic `TabularMDP` (`T(s,a) -> [(p, s')]`, `R(s,a,s')`) + sanity validation |
| `mdp/warehouse.py` | B | Option 4 robot-management MDP (72 states) and its parameters |
| `mdp/solvers.py` | B | Value Iteration (per-sweep history) and Policy Iteration (linear or iterative evaluation) |
| `mdp/export.py` | B | Export for MDP Explorer (JSON + CSV) and a checker for Explorer's answer |
| `mdp/sensitivity.py` | B | Sweeps over gamma and model parameters, plot |
| `mdp/env.py` | B | `WarehouseEnv.step(s, a) -> (s', r)` sampler: the only door Q-learning may use |
| `tests/test_mdp.py` | B | Row sums, VI == PI, hand-solved MDPs, env sampling |
| `docs/decision_log.md` | both | Design decisions (8 needed) |

## Component 3: the MDP

**State** `(battery, zone, queue, congestion)`:
battery EMPTY/LOW/MEDIUM/HIGH × zone DOCK/TRANSIT/PICK × queue EMPTY/SHORT/LONG
× congestion LOW/HIGH = **72 states** (limit 150).

**Actions** PICK, REPOSITION, RECHARGE, WAIT (all legal everywhere).

**Transitions** per step: action effect (battery drain, move, order completion) →
order arrival (p = 0.35) → congestion Markov chain (LOW→HIGH 0.2, HIGH→LOW 0.4).
Pick success depends on zone (0.3 / 0.6 / 0.9) and is ×0.6 in congestion.
If the battery hits EMPTY away from the dock, that is one "battery died" event:
the order in progress is lost and the drone is towed back to the dock in the same step.

**Rewards** +10 per on-time order (+4 if the queue was LONG, i.e. late), −1 per
queue level per step (idle backlog), −0.5 for flying or charging, −25 when the
battery dies away from the dock (lost order + tow, charged once). **gamma = 0.95**.

Raw outcomes that land in the same `s'` with different rewards are merged into
`P(s'|s,a)` and `R(s,a,s') = E[r | s,a,s']`; this keeps every expected value,
so the optimal policy is unchanged.

### Results (gamma = 0.95)

| | |
|---|---|
| Value Iteration | **222 sweeps**, stop when max\|V_k+1 − V_k\| < **1e-6** |
| Policy Iteration | **5 improvement steps** (exact linear-solve evaluation, start = all PICK) |
| Same optimal policy? | **Yes**, all 72 states; max value gap 1.8e-5 (≤ θγ/(1−γ) bound) |

Policy highlights: always RECHARGE at LOW battery; at MEDIUM battery it already
recharges in 9 of 18 states ("recharge early"); PICK with HIGH battery and orders
waiting; WAIT out congestion when the queue is LONG and HIGH battery is in the pick zone.

Sensitivity (`results/mdp/sensitivity.png`, `.csv`): higher gamma makes the
robot recharge earlier (MEDIUM-battery recharges 3 → 6 → 9 → 9 → 10 for
gamma 0.5 → 0.99); gamma 0.5 changes 15 of 72 actions vs baseline. Pick drain
probability and order reward shift only 0–5 states. The battery-died penalty
changes nothing from 5 to 50 because the optimal policy never lets the battery run
out; only at 0 does it stop recharging in 3 LOW-battery states.

### MDP Explorer check

Files are in `results/mdp/mdp_explorer/`:
`warehouse_mdp.json` (states, actions, gamma, per-state/action transitions with
probability and reward, plus our policy and values), `warehouse_mdp_transitions.csv`
and `warehouse_mdp_solution.csv`. Load the model in MDP Explorer, solve with the
same gamma, export or copy its policy/values to a CSV with `state,action,value`
columns, then:

```python
from mdp.warehouse import build_mdp
from mdp.solvers import policy_iteration
from mdp.export import compare_with_explorer
m = build_mdp(); r = policy_iteration(m)
print(compare_with_explorer(m, r.policy, r.V, "results/mdp/explorer_solution.csv"))
```

Save screenshots to `results/mdp/mdp_explorer/screenshots/`.

### Outputs for later deliverables (`results/mdp/`)

`summary.json` (counts, threshold), `vi_history.json` (V after every sweep, for
the visualization's step control), `pi_history.json`, `optimal_policy.csv`
(the offline optimum Q-learning is compared against), `vi_convergence.png`,
`sensitivity.png/.csv`, `mdp_events.jsonl` (logging hooks).

## For Q-learning (Days 3–4)

```python
from mdp.env import WarehouseEnv
env = WarehouseEnv(seed=0)
s = env.reset()
s2, r = env.step(s, action)   # samples the model; never read P or R directly
```

## Schema sign-off

- [ ] Partner A reviewed `shared/schemas.py`
- [x] Partner B reviewed `shared/schemas.py`
