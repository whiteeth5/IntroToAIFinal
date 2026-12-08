# Intro to AI Capstone: Warehouse and Drone Picker (Option 4)

One agent that combines search, CSP, game trees, an MDP, Q-learning and a
Bayes' net with VPI. This README currently covers Partner B's work: Component 3 (MDP planning),
Component 4 (Q-learning) and Component 5 (Bayes' net + VPI); Partner A adds
search/CSP/games sections.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the results (fixed, deterministic)

```bash
python -m scripts.run_mdp          # solve, compare VI/PI, export, sensitivity -> results/mdp/
python -m scripts.run_rl           # Q-learning, 2 strategies x 10 seeds (~25 s) -> results/rl/
python -m scripts.run_bayes        # Bayes' net, VE vs enumeration, VPI sweep -> results/bayes/
python -m scripts.run_integration  # all five components, easy/medium/hard seeds (~10 s) -> results/integration/
python -m scripts.run_warehouse_sim  # Partner A's demo: CSP + UCS/A* + game tree, 6 steps (medium) -> results/sim/
python -m scripts.visualize        # live Pygame view of the agent (see Visualization below)
python -m pytest tests -q          # unit tests
python3 -m scripts.run_search_experiments
python3 -m scripts.run_warehouse_sim
```

## Changing values (config.toml)

Every tunable number lives in [`config.toml`](config.toml) at the project root,
with a comment on each value. Edit it and re-run the script; no code changes needed.
The shipped values are the ones behind `results/`.

| Section | Controls |
|---|---|
| `[seeds]`, `[grid]` | difficulty seeds (11 / 22 / 33), grid size, extra obstacles per difficulty |
| `[mdp]` | discount `gamma`, transition probabilities (arrival, congestion, pick success, battery drain, charging), rewards and penalties |
| `[mdp.solver]`, `[mdp.sensitivity]` | VI stopping threshold `theta`; which parameters and values the sensitivity study sweeps |
| `[rl]`, `[rl.epsilon_decay]`, `[rl.optimistic]` | seeds, episodes, steps, learning-rate exponent, exploration settings for both strategies |
| `[bayes.cpts]`, `[bayes.utilities]` | every CPT entry; ship / discard utilities and the camera downtime cost |
| `[sim.world]`, `[sim.run]`, `[sim.rewards]`, `[sim.agent]` | integrated simulator: horizon, battery, orders and congestion per difficulty, default policy / game / inspection, rewards, totes |
| `[integration]`, `[search]`, `[warehouse_sim]` | experiment sizes for the remaining scripts |

To try a variant without editing the main file, put only the changed keys in another
file and point `WAREHOUSE_CONFIG` at it (a misspelled key is an error):

```bash
printf '[mdp]\ngamma = 0.9\n' > high_discount.toml
WAREHOUSE_CONFIG=high_discount.toml python -m scripts.run_mdp --out results/mdp_gamma09
```

Command-line flags such as `--episodes` still override the file for one run.

## Layout

| Path | Owner | What |
|---|---|---|
| `shared/schemas.py` | both | Shared `State`, `Action`, `WorldState`, `Order` schemas; seed convention; bucket mapping |
| `shared/logging_hooks.py` | both | JSON-lines event format the visualization reads |
| `config.toml`, `shared/config.py` | both | Every tunable value, and its loader (see "Changing values") |
| `mdp/core.py` | B | Generic `TabularMDP` (`T(s,a) -> [(p, s')]`, `R(s,a,s')`) + sanity validation |
| `mdp/warehouse.py` | B | Option 4 robot-management MDP (72 states) and its parameters |
| `mdp/solvers.py` | B | Value Iteration (per-sweep history) and Policy Iteration (linear or iterative evaluation) |
| `mdp/export.py` | B | Export for MDP Explorer (JSON + CSV) and a checker for Explorer's answer |
| `mdp/sensitivity.py` | B | Sweeps over gamma and model parameters, plot |
| `mdp/env.py` | B | `WarehouseEnv.step(s, a) -> (s', r)` sampler: the only door Q-learning may use |
| `rl/qlearning.py` | B | Tabular Q-learning; sees only `env.step` (imports nothing from `mdp/`) |
| `rl/compare.py` | B | Scores learned policies against the MDP optimum (evaluation only) |
| `bayes/factors.py` | B | Factors, Variable Elimination (min-degree order), brute-force enumeration |
| `bayes/network.py` | B | 6-node package-quality Bayes' net + camera node, CPTs, evidence sampler |
| `bayes/decision.py` | B | Ship/discard/inspect decision network, VPI, `should_inspect()` gate |
| `sim/world.py` | B | Simulator on Partner A's grid: seeded order bursts, congestion, battery |
| `sim/partner_b.py` | B | WorldState → MDP state, MDP/Q policy, per-turn jam belief, VPI package gate |
| `sim/episode.py` | both | The integrated episode loop calling all five components |
| `viz/session.py` | B | Steps the episode turn by turn and keeps history (no drawing code) |
| `viz/pygame_view.py` | B | Pygame window, controls, and the GIF/PNG backup export |
| `scripts/visualize.py` | B | Entry point: live window, or `--gif` for the backup recording |
| `tests/test_mdp.py` | B | Row sums, VI == PI, hand-solved MDPs, env sampling |
| `tests/test_rl.py` | B | Learner never imports the model, solves a hand MDP, reproducible |
| `tests/test_bayes.py` | B | CPT rows, VE == enumeration, explaining away, VPI ≥ 0 and edge cases |
| `tests/test_integration.py` | B | Every run uses all five components; reproducible; no battery deaths |
| `tests/test_viz.py` | B | Live session matches the batch run; back/forward history; every control works headless |
| `docs/decision_log.md` | both | Design decisions (8 needed) |

| `search/` | A | Grid pathfinding and admissible/consistent heuristics (`BFS`, `UCS`, `A*`) |
| `csp/` | A | Order-to-tote assignment CSP with MRV, LCV, forward checking, and AC-3 |
| `game/` | A | Minimax with alpha-beta pruning and Expectimax for aisle contention |
| `scripts/run_search_experiments.py` | A | Benchmark runner comparing search algorithms and heuristics across trials |
| `scripts/run_warehouse_sim.py` | A | Unified warehouse simulation runner connecting core AI modules |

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

## Component 4: Q-learning

The learner only calls `WarehouseEnv.step(s, a) -> (s', r)`. Every episode
starts at full battery, at the dock, no orders, clear aisles, and lasts 50
steps; gamma 0.95; learning rate 1/N(s,a)^0.6. Two strategies, 10 seeds each,
3,000 episodes:

| | ε-greedy, 1.0 → 0.05 | Optimistic Q₀ = 20, ε = 0.05 |
|---|---|---|
| Agreement with MDP policy, visited states | 90.7% (87.5–94.6) | 89.2% (83.3–94.4) |
| Agreement, all 72 states | 76.1% | 74.0% |
| Value gap at start state (V* = 6.87) | 0.21 | 0.23 |
| RECHARGE at MEDIUM battery (MDP: 9) | 10.4 | 10.2 |
| Battery deaths during training | 2,766 | 528 |
| … in the first 500 episodes | 1,560 | 141 |

Both find the optimal behaviour, including recharging early. Optimism learns
almost as well with about 5× fewer battery deaths, so it does not over-explore
into dangerous states here. Plots: `results/rl/learning_curves.png` (greedy-policy
value with min/max band, training reward, battery deaths); per-seed numbers in
`per_seed.csv`; side-by-side policies in `learned_vs_optimal_policy.csv`.

## Component 5: Bayes' net and VPI

Nodes (all binary): HandlingRoughness → DamagedItem (hidden) → BarcodeScanFail;
DamagedItem + ConveyorJam (hidden) → WeightScaleDeviation; ConveyorJam →
MotorTempHigh. The jam prior is 0.05, or 0.20 when aisles are congested (the
MDP's congestion feeds in). The decision network adds CameraFlagsDamage (95%
sensitive, 98% specific). All CPTs: `results/bayes/cpts.csv`.

Variable Elimination (min-degree order) equals brute-force enumeration on all 5
reported queries (`ve_vs_enumeration.csv`) and on every 2-evidence query in the
tests. Explaining away: P(Damaged | ScaleDev) = 0.46, but 0.28 once MotorTempHigh
is also seen.

Decision: ship (+$20 if OK, −$60 if damaged), discard (−$30 / −$5), or pause the
line for the camera first (downtime cost, default $5).

| Evidence | P(damaged) | Act now | VPI(camera) | At $5 downtime |
|---|---|---|---|---|
| none | 0.07 | ship | $2.51 | ship |
| BarcodeScanFail | 0.36 | ship | $18.23 | inspect first |
| WeightScaleDeviation | 0.46 | ship | $23.35 | inspect first |
| both | 0.87 | discard | $3.93 | discard |

Inspection stops being worthwhile when downtime cost exceeds VPI
(`results/bayes/vpi_sweep.png`). The main loop calls
`bayes.decision.should_inspect(evidence, downtime_cost)`, and
`bayes.network.sample_evidence(rng, congestion_high=...)` produces seeded readings.

## Integration (Days 5–6)

`sim/episode.py` runs one episode loop (300 turns, one drone, Partner A's 15×15
grid for the difficulty). Each turn the agent:

1. **Updates beliefs:** a motor-temperature reading → P(ConveyorJam) by VE.
2. **Solves the assignment subproblem:** when orders arrive, Partner A's CSP packs
   every pending order into totes (5 totes, 20 kg, 4 items, fragile/heavy rule).
   Partner A's CSP treats `deadline` as a time budget from now, so the loop passes
   deadlines as time remaining and leaves out orders that can no longer make it.
3. **Selects a high-level action** from the MDP (or Q-learning) policy on the
   bucketed state. The policy is re-queried only at decision points: the action
   finished, or the battery or queue bucket changed. Without this the drone
   oscillated between PICK and RECHARGE whenever congestion flickered.
4. **Plans movement with A\*** to that action's target: the next item in the
   current tote (one trip fetches one tote, up to 4 orders), the packing station,
   the dock, or the pick area.
5. **Reacts through the game tree** (expectimax, or alpha-beta with `game="alphabeta"`)
   when a congested cell is within 2 cells.
6. **Decides via VPI** for each delivered package: inspect only when VPI > downtime cost.

Results on the difficulty seeds (`results/integration/`, MDP policy, expectimax):

| Seed | Net utility | On time | Late | Undelivered | Battery deaths | Game-tree calls |
|---|---|---|---|---|---|---|
| easy (11) | 174 | 2 | 6 | 0 | 0 | 3 |
| medium (22) | 222 | 5 | 3 | 4 | 0 | 11 |
| hard (33) | 253 | 3 | 7 | 5 | 0 | 8 |

The Q-learning policy gives identical runs with expectimax; with alpha-beta it
needed one safety override (an EMPTY-battery state it rarely saw in training).
Inspection over 10 seeds per difficulty: the VPI gate earns $19.68 / $16.25 /
$16.98 per package vs $15.00 / $11.82 / $11.49 for always inspecting; never
inspecting is close ($18.08 / $16.20 / $17.48) because few packages are
suspicious. Plots: `integration.png`. Full per-turn event logs: `logs/`.

Most orders are late because of the layout: the one-way column 2 runs the full
height of the grid, so the dock and packing station (bottom-left) connect to the
shelves only through row 0, and every trip is about 30 cells each way.

## Visualization (Day 7): live Pygame view

Primary platform: **Pygame**. The window steps the real integrated episode
(`sim.episode.iter_episode`) one turn at a time, so the audience watches the agent
decide, and the presenter can pause, step, rewind and change settings live.

```bash
python -m scripts.visualize                                   # easy, MDP policy, expectimax
python -m scripts.visualize --difficulty hard --policy q --game alphabeta
python -m scripts.visualize --difficulty medium --gif         # backup: results/viz/episode_medium.gif + still PNG
```

| Key | Does |
|---|---|
| SPACE | play / pause |
| RIGHT / LEFT | step one turn forward / back (history is kept) |
| UP / DOWN | speed (1 to 32 turns per second) |
| R | restart the episode |
| 1 / 2 / 3 | easy / medium / hard seed |
| P, G, I | cycle policy (MDP/Q), game (expectimax/alpha-beta), inspection (VPI/never/always) |
| [ / ] | camera downtime cost -$1 / +$1 (watch the VPI gate change) |
| S | screenshot to `results/viz/` |
| ESC | quit |

The buttons along the bottom do the same with the mouse.

What is on screen, by component:
- **Grid (search, A):** shelves, the northbound one-way aisle, dock and packing
  station, congested cells (orange X), the A* path (blue line) and target ring.
- **Orders (CSP, A):** each pending order is coloured by the tote the CSP put it in;
  the tote the drone is filling now is outlined. The panel lists the totes.
- **Drone (MDP/Q, B):** coloured by battery bucket, with a trail and a badge for the
  number of items on board. The panel shows the MDP state, decoded, and the action,
  and whether it was re-decided this turn or overridden for safety.
- **Game tree (A):** a purple ring when the game tree runs this turn, with nodes,
  pruned branches, and whether it overrode the A* move.
- **Bayes' net + VPI (B):** P(conveyor jam) from this turn's motor reading, and for
  each delivered package: the sensor signals, P(damaged), VPI against the downtime
  cost, inspect or not, ship or discard, and the utility.
- **Event log:** the latest events from the shared logging hooks.

The simulation code (`viz/session.py`) is separate from the frame loop
(`viz/pygame_view.py`); the window only reads frames.

## Schema sign-off

- [x] Partner A reviewed `shared/schemas.py`
- [x] Partner A reviewed `shared/schemas.py` (signed off 2026-12-07)
- [x] Partner B reviewed `shared/schemas.py`
