# Decision log (target: at least 8 entries)

Format: decision · alternatives considered · evidence for the choice.

## 1. MDP state discretization: 4 battery × 3 zone × 3 queue × 2 congestion = 72 states (Partner B)

- **Alternatives:** exact grid cell for zone (≈100+ cells → thousands of states);
  5 battery levels × 4 zones × 4 queue levels × 3 congestion = 240 states (over the 150 limit);
  3 battery levels (no "early recharge" decision possible, only full/low/empty).
- **Evidence:** 72 states solves in under a second (VI 222 sweeps, PI 5 steps), leaves
  room under the 150 cap, and the policy is readable as a table. Four battery levels are
  the minimum that let us test the brief's "does it recharge early?" question:
  the policy recharges at MEDIUM in 9 of 18 MEDIUM states, so the distinction matters.
  Exact positions belong to Partner A's A* layer, not the MDP.

## 2. Discount factor gamma = 0.95 (Partner B)

- **Alternatives:** 0.9 (brief's suggested starting range), 0.99.
- **Evidence:** sensitivity sweep (`results/mdp/sensitivity.csv`). From 0.9 to 0.95 only
  2 of 72 actions change; 0.99 changes 2 more but needs 1,168 VI sweeps instead of 222.
  At 0.5 the robot becomes myopic (15 actions change, early recharges drop from 9 to 3),
  which is wrong for a battery that must last a whole shift. An effective horizon of
  about 20 steps (1/(1−γ)) covers a full charge-pick-recharge cycle.

## 3. Reward scale: +10 order, −1/queue level, −0.5 move, −25 battery died (Partner B)

- **Alternatives:** a −1000 "battery death" penalty; reward only completed orders with no
  backlog cost; separate penalties for running empty (−15) and the rescue tow on the next
  step (−10). That was our first version, but the two always happened together, so they
  were double bookkeeping for one event and made hand Bellman backups harder.
- **Evidence:** the plan's pitfall: huge penalties swamp everything else and make values
  hard to explain. All magnitudes are within ~1.5 orders of magnitude (test
  `test_reward_magnitudes_reasonable`). Without a backlog cost the robot had no reason to
  hurry when orders pile up. Merging the two penalties into one −25 event with a
  same-step tow left the optimal policy identical in all 72 states. The battery-died
  sweep (5–50) changes no action; only at 0 does the robot stop recharging in 3 LOW
  states, so the behaviour comes from lost orders and tow time, not from one big number.

## 4. Stopping rule for Value Iteration: max |V_k+1 − V_k| < 1e-6 (Partner B)

- **Alternatives:** fixed number of sweeps; the tighter ε(1−γ)/2γ bound.
- **Evidence:** at 1e-6 the VI policy equals the PI policy in all 72 states and the value
  gap is 1.8e-5, within the theoretical γθ/(1−γ) = 1.9e-5. Unit tests use 1e-9 to check
  values to 1e-6.

## 5. Policy Iteration evaluation: exact linear solve (Partner B)

- **Alternatives:** iterative evaluation (also implemented, `method="iterative"`).
- **Evidence:** with 72 states the 72×72 solve is instant and exact; both methods give the
  same policy (test `test_iterative_pi_matches_linear_pi`). PI converges in 5 improvement
  steps from an all-PICK start, and from random starts to the same policy.

## 6. Q-learning exploration: optimistic start (Q₀ = 20) + ε = 0.05 vs ε-greedy decaying 1.0 → 0.05 (Partner B)

- **Alternatives:** pure greedy with optimism; a constant ε; Q₀ = V_max = 200 (10/(1−γ)).
- **Evidence:** 10 seeds × 3,000 episodes each (`results/rl/`). Both reach about the same
  policy (strict agreement with the MDP on visited states: 90.7% decay vs 89.2% optimistic;
  value gap at the start state 0.21 vs 0.23 reward units, out of 6.87). The big difference is safety while learning:
  ε-decay ran the battery out 2,766 times on average, optimism 528, and in the first 500
  episodes 1,560 vs 141. So in this domain optimism does **not** over-explore into dangerous
  states; random ε exploration does. Q₀ = 20 sits just above the best true value (≈16), so
  optimism washes out quickly; Q₀ = 200 would take far longer. A small ε stays because pure
  greedy can stop trying an action after one unlucky battery death.

## 7. Q-learning setup: fixed start, α = 1/N(s,a)^0.6, 3,000 × 50-step episodes (Partner B)

- **Alternatives:** random start states; constant α = 0.1; fewer episodes.
- **Evidence:** every episode starts like a real shift (full battery, at the dock, no
  orders, clear aisles). The cost: only ~56 of 72 states are visited ≥ 100 times (the 12
  EMPTY-away-from-dock states are unreachable by design), so agreement is reported both on
  all states (76% / 74%) and on visited states (~90%). The decaying α averages out the noisy
  rewards (pick success, arrivals); value curves flatten by ~2,000 episodes
  (`learning_curves.png`). Q-learning does find recharge-early: it recharges in 10.4 / 10.2
  visited MEDIUM-battery states vs the MDP's 9.

## 8. Bayes' net structure, CPTs and camera accuracy (Partner B)

- **Alternatives:** BarcodeScanFail also caused by ConveyorJam; a 5-node net without
  MotorTempHigh; a perfect camera.
- **Evidence:** the 6-node net (HandlingRoughness → DamagedItem; DamagedItem + ConveyorJam →
  WeightScaleDeviation; DamagedItem → BarcodeScanFail; ConveyorJam → MotorTempHigh) has two
  hidden causes sharing one noisy sensor, which shows explaining away:
  P(Damaged | ScaleDev) = 0.46 drops to 0.28 once the motor runs hot. CPT numbers are
  plausible estimates (3% base damage rate, 15% when handled roughly, jams 4× likelier in
  congestion); see `results/bayes/cpts.csv`. The camera is 95% sensitive / 98% specific: a
  perfect camera makes VPI trivial, and a test checks VPI = 0 when the camera is pure noise.
  VPI(Camera) is $2.51 with no evidence but $18.23 after a barcode failure and $23.35 after a
  scale deviation, so with the default $5 downtime the robot inspects only suspicious packages.

## 9. Integration: re-decide only at decision points; one tote per trip (Partner B)

- **Alternatives:** query the MDP policy every turn; fetch one order per trip.
- **Evidence:** querying every turn made the drone turn back mid-aisle whenever
  congestion flickered between LOW and HIGH (B2-T-Q2-C1 → RECHARGE, B2-T-Q2-C0 → PICK).
  Re-deciding only when the action finishes or the battery or queue bucket changes
  removed the oscillation; while charging at the dock it also waits until the battery
  is full, so it does not leave at 71% and turn straight back.
  Fetching a whole CSP tote per trip uses the CSP's output and cut the number of
  ~60-cell round trips; one order per trip delivered only 4 orders in 300 turns.

## 10. Game-tree evaluation: a blocked route is a delay, not a dead end (Partners A and B)

- **Alternatives:** keep −50 for "no path around congestion"; shorten the one-way column.
- **Evidence:** in `run_warehouse_sim` the alpha-beta drone stood still for all 6 steps.
  One adversarial congestion cell in one-way column 2 removes every path, so every
  move scored about −44 and the slightly lower battery drain of waiting broke the tie.
  Scoring a blocked route as clear-route distance + 5 (wait cost) makes the drone
  move every step under both minimax and expectimax. The integration results are
  unchanged. A regression test is in `tests/test_integration.py`. Shortening the
  one-way column was done next (entry 11).

## 11. One-way aisle only through the shelving rows (Partners A and B)

- **Alternatives:** keep column 2 one-way for the full grid height; remove the one-way aisle.
- **Evidence:** the full-height version blocked every east–west crossing of column 2
  except row 0, so the dock and packing station (bottom-left) reached the shelves
  only by a ~30-cell detour. Integration (MDP, expectimax) delivered 2/5/3 orders
  on time and left 0/4/5 undelivered on easy/medium/hard. With the aisle limited to
  rows 2–12 (bottom and top cross-aisles two-way) it delivers 8/6/7 on time and
  nothing undelivered; net utility goes from 174/222/253 to 235/324/367. The search
  experiment still shows the point of the aisle: all algorithms find the same
  optimal costs, and A* with the one-way-aware heuristic expands the fewest nodes.
