# HW7 submission — Blackjack

## AI-use declaration

- **Claude (Anthropic)** — explained the four methods. It worked through the Part A counts and the Part B calculations with me; I wrote them out and checked them by hand on paper (photos in [`paper/`](paper/)). It also wrote most of the Python code for Parts C and D and drafted the explanations in this file. I ran the programs, compared the replay with my paper work and checked the saved results in `outputs/`.
- No other AI tools were used.

## Setup and reproduction

Versions used: Python 3.13, `gymnasium==1.4.0`, `numpy==2.5.3`, `matplotlib==3.11.2` (pinned in `requirements.txt`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python paper_replay.py              # Part C  -> outputs/paper-replay/
python part_d_fixed.py              # Part D, fixed-policy evaluation -> outputs/fixed-policy/
python part_d_qlearning.py          # Part D, Q-learning + frozen evaluation -> outputs/qlearning/
```

No API key or GPU is needed. Everything is seeded, so the commands reproduce the same files (about 20 seconds in total).

| File | Purpose |
| --- | --- |
| `learners.py` | The four learners, written from scratch: `ModelBasedLearner`, `EveryVisitMC`, `TD0`, `QLearner`, plus the fixed policy. They only receive `(s, a, r, s')` transitions. |
| `blackjack_env.py` | Gymnasium side: plays one game with `reset()`/`step()`, logs it, turns the terminal step into `END`, has the 100-action safety limit. |
| `paper_replay.py` | Part C: replays `data/paper-games.csv` exactly and compares with my paper values. |
| `part_d_fixed.py` | Part D: 3 × 10 000 fixed-policy games, model-based / Monte Carlo / TD(0) checkpoints. |
| `part_d_qlearning.py` | Part D: Q-learning (ε = 0.2 and ε = 0), frozen greedy evaluation vs. the baseline, plot. |
| `tables.py` | Prints value / policy grids (player sum × dealer card, separate for usable ace). |

**The game as an MDP.** The state the learner sees is the observation *(player sum, dealer showing card, usable ace)*. The actions are 0 = stick and 1 = hit. The reward is +1 for a win, −1 for a loss, 0 for a draw, and 0 for every hit that does not bust. A game ends when the player sticks (the dealer then draws to at least 17) or busts. With γ = 1 the value is just the expected final result.

**Why the usable-ace flag is needed.** The same sum can have a different future. Soft 17 (A+6) can never bust on a hit, because the ace can drop to 1. Hard 17 busts on any card from 5 to 10. Without the flag these two would share one value and one action, and the state would not be Markov.

## Part A — Count states and actions

Paper answers: [`paper/`](paper/). Summary:

**Blackjack.**
- The restricted table has 10 sums (12–21) × 10 dealer cards × 2 ace flags = **200** observation entries. This is exact for this restricted representation.
- There are 2 action labels, so the Q-table has 200 × 2 = **400** entries.
- The count leaves out sums 4–11 (real decisions, but a hit cannot bust there) and the `END` marker.
- It is only part of the state. The full state also holds the dealer's hidden card, the actual cards and whose turn it is.
- The same observation can hide different card situations. For example, (18, 6, no) can be player 10+8 with the dealer hiding a K, or player 5+6+7 with the dealer hiding a 2.
- The learner must not get the hidden card. A real player cannot see it, so a policy that used it could not be played. It is part of the randomness that the transition probabilities average over.

**Durak** (2 players, 36 cards, no transfers).
- A player can receive C(36,6) = **1 947 792** unordered hands. Order is ignored because a hand is a set. A hand alone is not a game state.
- If I know my 6 cards and the exposed trump, 36 − 6 − 1 = 29 cards are unknown. That gives C(29,6) = **475 020** candidate opponent hands.
- This is still not the full hidden state: the order of the 23 unknown stock cards (up to 23! orders) decides future draws.
- An opening attack with 6 distinct cards has **6** legal actions. The action labels are 36 card plays + pick up + end attack = 38.
- Against 10♣ with trumps ♥, the legal defences are A♣, 7♥, Q♥ and pick up: **4** legal actions. 6♣ and 9♣ are too low, and 8♠ is the wrong suit and not a trump.
- A full simulator must store both hands, the trump, the stock order, the discards, the attack/defence pairs, the roles, the phase and the turn. The player only sees their own hand, the trump card, the table, the discards, the stock size and the opponent's hand size. So the same visible table can hide different opponent hands and different futures.

**Tic-tac-toe.**
- There are 3⁹ = **19 683** encodings. This is an upper bound, not the reachable count:
  1. #X must equal #O or #O + 1.
  2. Play stops at the first win.
- The exact number of legal positions is 5 478.
- There are 9 action labels. In the given position X = 2 and O = 2, so it is X's turn. The legal placements are (2,1), (2,3), (3,1), (3,2) and (3,3): **5**.
- In a legal game the board already decides the turn, so multiplying by 2 does not count legal states.

**Nim** (labeled piles, start 2, 3, 4).
- There are 3 · 4 · 5 = **60** pile configurations.
- Adding the player to move gives 60 · 2 = **120** encodings. Not all of them are reachable; for example, (2,3,4) with player 2 to move never happens.
- The legal actions are:
  - (2,3,4): **9** actions — (1,1) (1,2) (2,1) (2,2) (2,3) (3,1) (3,2) (3,3) (3,4).
  - (0,1,2): **3** actions — (2,1) (3,1) (3,2).
  - Terminal (0,0,0): **0** actions.
- "Choose a pile" alone is incomplete, because the number of stones removed is also part of the action.
- Unlabeled piles would merge permutations: the 60 configurations become 28 multisets, and actions are then described by pile size rather than by label.

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12–21, dealer 1–10, usable ace) | 10 · 10 · 2 = 200 | part of the state (restricted observations) | stick / hit; Q-table 400 | 2 | dealer's hidden card, future cards |
| Durak | one player's hand | C(36,6) = 1 947 792 (opponent: C(29,6) = 475 020) | component of the state | play one of 36 cards, pick up, end attack (38 labels) | 6 (opening), 4 (defence) | opponent hand, stock order |
| Tic-tac-toe | 9 cells, each empty/X/O | 3⁹ = 19 683 | upper bound (encodings) | 9 squares | 5 | none |
| Nim | (pile1, pile2, pile3) + player | 3 · 4 · 5 · 2 = 120 | encoding count | (pile, number removed) | 9 / 3 / 0 | none |

Durak would need by far the largest Q-table, because of its huge state space and hidden information; tic-tac-toe comes next. The number of action labels is a fixed list in the code, while the legal actions depend on the position (occupied squares, suit rules, empty piles), so the two need not be equal.

## Part B — Paper calculations

Photos of the original paper work for all four methods: [`paper/`](paper/), committed before any learning code. The final results:

| Method | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| Model-based V1 = V2 | −1/3 | 0 | 0 | 0 | 0 |
| Every-visit MC (n) | −1/3 (3) | 0 (2) | 0 (1) | 0 (1) | 0 (1) |
| TD(0) after pass 1 | −0.08 | −0.01 | 0 | 0 | 0 |
| TD(0) after pass 2 | −0.14003 | −0.0181 | 0 | 0 | 0 |
| Q-learning Q(stick) / Q(hit) after pass 2 | 0* / −0.13922 | −0.0181 / 0* | 0* / 0 | 0* / 0 | 0 / 0* |
| Greedy action | stick (untried) | hit (untried) | tie | tie | tie |

\* untried action, still at its initial 0.

The learned model is T(A,hit,B) = 2/3 with R = 0, T(A,hit,END) = 1/3 with R = −1, and T(B,stick,END) = 1 with mean R = (+1 − 1)/2 = 0; C, D and E have one outcome each. The pairs (A,stick), (B,hit), (C,stick), (D,stick) and (E,hit) are unobserved.

The sample probabilities need not match the real game. From 18 the true chance of drawing a 2 is 1/13 (sample: 2/3), and the true chance of busting is about 10/13 (sample: 1/3). Three constructed games are not a representative sample.

**Untried actions.** An untried action's 0 is only the starting value, not evidence. Hitting at 20 (B) busts on every card except an ace, yet it looks "best" because its 0 beats −0.0181.

**Why the four tables disagree.** Model-based and Monte Carlo use all the data as exact averages (V(A) = −1/3). TD and Q-learning only move 10% per update and saw the data twice. TD bootstraps from V(B), while Q-learning bootstraps from max(Q(B,stick), untried Q(B,hit) = 0). That is why A differs: −0.14003 vs −0.13922. The prescribed replay only checks the update rules; it does not test action selection or exploration.

## Part C — Reproduce the calculations

Command: `python paper_replay.py`.

- Output: [`outputs/paper-replay/replay_output.txt`](outputs/paper-replay/replay_output.txt). It holds the counts, model, both sweeps, MC returns/counts/averages, every TD and Q update, and the final tables.
- Full comparison of all **92** values: [`outputs/paper-replay/comparison.md`](outputs/paper-replay/comparison.md) (also `.csv`).
- The largest |difference| is **2.8e-17**, which is floating-point rounding (e.g. 0.1 is not exact in binary). Fractions such as 2/3 are kept as fractions on paper, and the program keeps full precision.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | T(A,hit,B) | model | 2/3 | 0.6666666666666666 | 0 | same; 2/3 written as a fraction |
| Model-based | R(B,stick,END) | model | 0 | 0.0 | 0 | mean of +1 and −1 |
| Model-based | V1(A) | sweep 1 | −1/3 | −0.3333333333333333 | 0 | 2/3·0 + 1/3·(−1) |
| Model-based | V2(A) | sweep 2 | −1/3 | −0.3333333333333333 | 0 | V1(B) = 0, so unchanged |
| Monte Carlo | V(A), n = 3 | one pass | −1/3 | −0.3333333333333333 | 0 | (1 − 1 − 1)/3 |
| Monte Carlo | V(B), n = 2 | one pass | 0 | 0.0 | 0 | (1 − 1)/2 |
| TD(0) | V(A), update 7 | pass 1, game 4 | −0.08 | −0.08 | 0 | target uses V(B) = 0.1 |
| TD(0) | V(B), update 8 | pass 1, game 4 | −0.01 | −0.010000000000000009 | −8.7e-18 | 0.1 + 0.1·(−1.1); float rounding only |
| TD(0) | V(A), update 15 | pass 2, game 4 | −0.14003 | −0.14003000000000002 | −2.8e-17 | float rounding only |
| Q-learning | Q(A,hit), update 9 | pass 2, game 1 | −0.072 | −0.07200000000000001 | −1.4e-17 | max uses untried Q(B,hit) = 0, not −0.01 |
| Q-learning | Q(A,hit), update 15 | pass 2, game 4 | −0.13922 | −0.13922 | 0 | max(0.091, 0) = 0.091 |
| Q-learning | Q(B,stick), update 16 | pass 2, game 4 | −0.0181 | −0.018100000000000005 | −3.5e-18 | final; float rounding only |

No discrepancies were found between paper and program, so no corrections were needed. Any crossed-out working on the paper photos is kept as it was.

## Part D — Simulated games

### Fixed-policy value estimates

Each seed (11, 22, 33) plays 10 000 games with "hit below 20". The environment is seeded only at the first reset. The **same saved games in the same order** were fed to the three learners. Files:

- Logs, one row per action (seed, game, step, observation, action, reward, next observation, terminal flag, learner's next state with `END`): [`outputs/fixed-policy/logs/`](outputs/fixed-policy/logs/).
- Value and visit grids after 100, 1 000 and 10 000 games, separate for usable / no usable ace: [`tables_seed11.md`](outputs/fixed-policy/tables_seed11.md), [`tables_seed22.md`](outputs/fixed-policy/tables_seed22.md), [`tables_seed33.md`](outputs/fixed-policy/tables_seed33.md). All values with visits and status are in [`values.csv`](outputs/fixed-policy/values.csv).
- Model-based convergence and coverage: [`model_convergence.md`](outputs/fixed-policy/model_convergence.md). Chosen states: [`compare_states.md`](outputs/fixed-policy/compare_states.md).

The baseline itself is poor: mean reward −0.342, −0.351 and −0.359 per seed, with about 29–30% wins.

**Model-based evaluation.**
- Every checkpoint converged (change < 1e-6) after 5–12 synchronous sweeps, far below the 10 000 limit. The learned model has no cycles: the sum only grows, and a soft hand can only turn hard at 12 or more, never back.
- **Coverage.** After 100 games only 96–118 of the 280 states (sums 4–21 × dealer 1–10, plus usable-ace sums 12–21) were visited. After 1 000 games 243–247 were visited, and after 10 000 games all 280.
- Unvisited states are shown as `—`. They are not zeros, and no gaps were filled from game rules.
- Only the policy's own action is ever observed. At 10 000 games that is 280 observed (s,a) pairs and **280 unobserved** ones, which stay marked unobserved. They are not needed to evaluate this fixed policy.
- **Missing successor information.** No visited state had a missing or unvisited successor: 0 "policy action unobserved" and 0 "affected" at every checkpoint. The data come from the same policy, so every nonterminal next state was played on from, and its policy action was observed. The code still checks this and would leave such values empty.

**Comparing the methods** (from `compare_states.md`):
- **Stick states** (e.g. (20, 10, no), about 600 visits): model-based and Monte Carlo are identical (+0.416 / +0.417 / +0.455 by seed). After a stick the next state is always `END`, so the model's estimate is exactly the sample average.
- **TD(0)** with a constant α = 0.1 is noisier: +0.439 / +0.094 / +0.493. It is roughly an average of only the last ~10–20 returns, so even at 600 visits it does not settle.
- **Hit states** (e.g. (18, 10, no), about 420 visits): model-based −0.759 / −0.719 / −0.732, MC −0.737 / −0.716 / −0.728, TD −0.943 / −0.782 / −0.827. Model-based and MC are close but not equal, because the model reuses what happened from the next states in *other* games.
- **Rare states** (e.g. (12, 1, usable ace), 3–6 visits; (4, 7, no), 2–6 visits) disagree a lot:
  - (12, A, soft), seed 11: model −0.595, MC −0.200, TD −0.087.
  - MC is an average of a handful of returns.
  - TD has made only a few 10% steps away from its starting 0. Early TD updates also bootstrapped from successors that were still at their initial 0.
  - The model-based value borrows the many observed games from the next states, so it is the most stable here.
- **With more games** all three methods move closer together at frequently visited states (compare 100 → 1 000 → 10 000). Rare states stay uncertain even after 10 000 games. No exact reference value is supplied, so "closer to each other" is the evidence, not "closer to the truth".

### Q-learning and baseline evaluation

Training: 50 000 games per seed, α = 0.1, γ = 1, tables start at 0.
- Exploration uses ε = 0.2 with a uniform choice of action.
- Greedy ties are broken randomly with `np.random.default_rng(training seed)`.
- The same was repeated with ε = 0.

Evaluation: each table is frozen and played greedily (no exploration, no updates) for 10 000 new games. The environment is restarted with the paired evaluation seed for **each** policy. Different actions still consume cards differently, so the deals diverge after the first different decision.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Q-learning greedy, trained ε = 0.2 | 1011 | 4204 | 4894 | 902 | 0 | −0.0690 |
| 11 | Q-learning greedy, trained ε = 0 | 1011 | 4102 | 4900 | 998 | 0 | −0.0798 |
| 11 | fixed baseline (hit below 20) | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 22 | Q-learning greedy, trained ε = 0.2 | 1022 | 4209 | 4847 | 944 | 0 | −0.0638 |
| 22 | Q-learning greedy, trained ε = 0 | 1022 | 4161 | 4909 | 930 | 0 | −0.0748 |
| 22 | fixed baseline (hit below 20) | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 33 | Q-learning greedy, trained ε = 0.2 | 1033 | 4178 | 4941 | 881 | 0 | −0.0763 |
| 33 | Q-learning greedy, trained ε = 0 | 1033 | 4227 | 4877 | 896 | 0 | −0.0650 |
| 33 | fixed baseline (hit below 20) | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |

**Cut-offs.** The 100-action safety limit was never reached in training, evaluation or the fixed-policy runs ([`outputs/qlearning/cutoffs.txt`](outputs/qlearning/cutoffs.txt)), so no games were excluded. A game always ends by sticking or busting long before 100 actions.

### Plots and learned policies

- Training curve, mean reward per block of 1 000 games: [`outputs/qlearning/training_curve.png`](outputs/qlearning/training_curve.png).
  - Left and middle panels: **training** with ε = 0.2 and ε = 0.
  - Right panel: **frozen evaluation**, separately.
  - The dashed line is the baseline's evaluation mean.
- Q-values, state-action visit counts and greedy actions for every state: [`outputs/qlearning/q_tables.csv`](outputs/qlearning/q_tables.csv).
- Hit/stick grids and counts, separate for usable / no usable ace: [`policy_seed11_eps0.2.md`](outputs/qlearning/policy_seed11_eps0.2.md), [`policy_seed11_eps0.0.md`](outputs/qlearning/policy_seed11_eps0.0.md), and likewise for seeds 22 and 33.
- Block means: [`training_blocks.csv`](outputs/qlearning/training_blocks.csv).

![training curve](outputs/qlearning/training_curve.png)

### Explain your results

**Prediction vs. control.**
- Model-based learning **learns a model** (T, R) and then computes state values for the supplied policy.
- Monte Carlo and TD(0) learn **state values** of the supplied policy directly. These three only *evaluate* "hit below 20"; they never choose actions.
- Q-learning learns **action values** and *chooses* actions (control). Its greedy policy is the result.

**Terminal transitions.** On the step that ends a game, the next state is `END` with continuation 0. The TD and Q targets are therefore just the reward (+1, −1 or 0). The Monte Carlo return of the last state is that reward, and in the model `END` has no value to look up. Gymnasium still returns an observation after the end (e.g. a sum of 25), but the learners never use it as a state.

**Usable aces.** The learned greedy tables hit much more with a usable ace. For seed 11, ε = 0.2:
- No usable ace: stick from 18 up everywhere, mostly stick on 13–16 against dealer 2–6, and hit on 12–15 against 7–A. There is some noise, e.g. stick on 16 against 9 and 10, hit on hard 17 against 7–9 and A.
- Usable ace: hit on soft 12–17 almost everywhere and often on soft 18 too, because a soft hand cannot bust on one card.
- This is the same reason the flag must be in the state.

**Exploration and coverage.**
- With ε = 0.2, all but at most one state-action pair per seed was tried. About 50–63 pairs still had fewer than 10 updates, and those Q-values are noisy. This shows in a few strange cells, such as standing on hard 7 against a 3 for seed 11.
- With ε = 0, the agent explored only through random tie-breaks between zeros. 16–21 pairs were never tried and about 140 had fewer than 10 updates.
- This caused real lock-in mistakes:
  - Seed 11 always **hits on soft 21 against a 4**: Q(stick) was never tried and stays 0, while Q(hit) = +0.28 > 0. Seed 22 does the same on soft 21 against an 8 (Q(hit) = +0.16).
  - Seeds 22 and 33 hit on soft 20 against a 2 or 5 after one or two unlucky sticks.
- An untried action's 0 is not evidence that it is bad, which is exactly the Part B lesson.

**Training vs. evaluation.**
- Training rewards with ε = 0.2 (about −0.15) look worse than ε = 0 (about −0.08), because 20% of moves are random during training.
- After freezing, the two are close: ε = 0.2 gives −0.069 / −0.064 / −0.076 and ε = 0 gives −0.080 / −0.075 / −0.065.
- With 10 000 games the standard error of a mean reward is about 0.0095, so ε = 0.2 vs. ε = 0 is **not** a clear difference. It even reverses for seed 33.

**Variation across seeds** is about ±0.01 for the same setting, which is the same size as the evaluation noise.

**Did Q-learning improve on the baseline?** Yes, for **all three seeds and both ε**: about −0.06 to −0.08 against −0.350 to −0.355 for "hit below 20".
- That is a gain of roughly 0.28 per game, more than 20 standard errors of the difference (≈ 0.013), with about 1 200 more wins per 10 000 games.
- The baseline hits on 12–19 even against weak dealer cards and busts often. The learned policy sticks much earlier.
- Finite training did not reach a perfect policy: the noisy cells and the ε = 0 lock-ins above remain. More games or decaying ε would be needed.
