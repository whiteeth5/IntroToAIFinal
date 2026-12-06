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

## 6–8. To do

Candidates: Q-learning exploration strategy (Days 3–4), epsilon schedule, Bayes' net
structure and sensor cost, Partner A's heuristics and CSP ordering.
