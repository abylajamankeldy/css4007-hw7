"""Part D (second half): learn actions with Q-learning, then evaluate frozen tables vs the baseline.

Usage:  python part_d_qlearning.py
Writes: outputs/qlearning/training_blocks.csv        mean training reward per 1 000 games
        outputs/qlearning/q_tables.csv               Q(stick), Q(hit), visit counts, greedy action, every state
        outputs/qlearning/policy_seed{S}_eps{E}.md   greedy hit/stick grids + counts, by usable ace
        outputs/qlearning/evaluation.csv / .md       frozen greedy policies vs fixed baseline, 10 000 games each
        outputs/qlearning/cutoffs.txt                games stopped by the 100-action safety limit
        outputs/qlearning/training_curve.png         training curve (blocks) + evaluation results

Обучение: 50 000 игр на seed 11, 22, 33; alpha 0.1, gamma 1.0, epsilon 0.2 и отдельно epsilon 0.
Exploration и разбивка ничьих — через генератор np.random.default_rng(seed).
Оценка: таблица заморожена, только жадные действия, без обновлений; seed оценки 1011/1022/1033,
среда перезапускается с этим seed для каждой политики.
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blackjack_env import make_env, play_game, outcome
from learners import STICK, HIT, QLearner, fixed_policy
from tables import grid, all_states

TRAIN_SEEDS = [11, 22, 33]
EVAL_SEED = {11: 1011, 22: 1022, 33: 1033}
EPSILONS = [0.2, 0.0]
N_TRAIN, N_EVAL, BLOCK = 50_000, 10_000, 1_000
OUT = os.path.join("outputs", "qlearning")


def train(seed, epsilon):
    env = make_env()
    rng = np.random.default_rng(seed)                 # для exploration и ничьих
    q = QLearner(alpha=0.1, gamma=1.0)
    rewards, cutoffs = [], []
    for i in range(N_TRAIN):
        g = play_game(env, lambda s: q.act(s, epsilon, rng), seed=seed if i == 0 else None,
                      on_transition=q.update)
        rewards.append(g["reward"])
        if g["cutoff"]:
            cutoffs.append(i + 1)
    env.close()
    return q, np.array(rewards), cutoffs


def evaluate(choose_for_rng, eval_seed):
    """10 000 games, env restarted with eval_seed; choose_for_rng(rng) -> choose_action(s)."""
    env = make_env()
    rng = np.random.default_rng(eval_seed)            # только для разбивки ничьих в жадном выборе
    choose = choose_for_rng(rng)
    counts = {"win": 0, "loss": 0, "draw": 0, "cutoff": 0}
    total = 0.0
    for i in range(N_EVAL):
        g = play_game(env, choose, seed=eval_seed if i == 0 else None)
        counts[outcome(g)] += 1
        if not g["cutoff"]:
            total += g["reward"]
    env.close()
    done = N_EVAL - counts["cutoff"]
    return dict(counts, mean=total / done)


def greedy_label(q, s):
    if q.N[(s, STICK)] == 0 and q.N[(s, HIT)] == 0:
        return "unvisited"
    ties = q.greedy_actions(s)
    return "tie" if len(ties) == 2 else ("stick" if ties[0] == STICK else "hit")


def main():
    os.makedirs(OUT, exist_ok=True)
    tables, curves, cut_log, eval_rows = {}, {}, [], []
    for seed in TRAIN_SEEDS:
        for eps in EPSILONS:
            q, rewards, cutoffs = train(seed, eps)
            tables[(seed, eps)] = q
            curves[(seed, eps)] = rewards.reshape(-1, BLOCK).mean(axis=1)
            cut_log += [(seed, eps, c) for c in cutoffs]
            print(f"train seed {seed} eps {eps}: mean reward {rewards.mean():+.4f}, "
                  f"last block {curves[(seed, eps)][-1]:+.3f}, cut-offs {len(cutoffs)}")

    # ---------- frozen evaluation (greedy, no updates) + baseline, same eval seed for each policy
    for seed in TRAIN_SEEDS:
        es = EVAL_SEED[seed]
        for eps in EPSILONS:
            q = tables[(seed, eps)]

            def chooser(rng, q=q):
                def choose(s):
                    ties = q.greedy_actions(s)
                    return ties[0] if len(ties) == 1 else int(rng.choice(ties))
                return choose
            r = evaluate(chooser, es)
            eval_rows.append([seed, f"Q-learning greedy (trained eps {eps})", es, r["win"], r["loss"], r["draw"], r["cutoff"], r["mean"]])
        r = evaluate(lambda rng: fixed_policy, es)
        eval_rows.append([seed, "fixed baseline (hit below 20)", es, r["win"], r["loss"], r["draw"], r["cutoff"], r["mean"]])
    for row in eval_rows:
        print("eval", row)

    # ---------- files
    with open(os.path.join(OUT, "training_blocks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epsilon", "block", "games", "mean_reward"])
        for (seed, eps), c in curves.items():
            for b, m in enumerate(c, start=1):
                w.writerow([seed, eps, b, f"{(b - 1) * BLOCK + 1}-{b * BLOCK}", f"{m:.4f}"])
    with open(os.path.join(OUT, "q_tables.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epsilon", "player_sum", "dealer_showing", "usable_ace",
                    "q_stick", "q_hit", "n_stick", "n_hit", "greedy"])
        for (seed, eps), q in tables.items():
            for s in all_states():
                w.writerow([seed, eps, *s, repr(q.Q[(s, STICK)]), repr(q.Q[(s, HIT)]),
                            q.N[(s, STICK)], q.N[(s, HIT)], greedy_label(q, s)])
    mark = {"hit": "H", "stick": "S", "tie": "=", "unvisited": "·"}
    for (seed, eps), q in tables.items():
        lines = [f"# Q-learning greedy policy — seed {seed}, epsilon {eps}, {N_TRAIN} training games", "",
                 "`H` = hit, `S` = stick, `=` = tie (both Q equal, broken randomly when acting), `·` = never visited.",
                 "Counts are `stick/hit` updates of each pair.", ""]
        for ace in (0, 1):
            lines += grid("Greedy action", lambda s: mark[greedy_label(q, s)], ace)
            lines += grid("Visit counts stick/hit", lambda s: f"{q.N[(s, STICK)]}/{q.N[(s, HIT)]}", ace)
            lines += grid("Q(stick) / Q(hit)", lambda s: f"{q.Q[(s, STICK)]:+.2f} / {q.Q[(s, HIT)]:+.2f}", ace)
        with open(os.path.join(OUT, f"policy_seed{seed}_eps{eps}.md"), "w") as f:
            f.write("\n".join(lines))
    head = ["Training seed", "Policy", "Evaluation seed", "Wins", "Losses", "Draws", "Cut-offs", "Mean reward"]
    with open(os.path.join(OUT, "evaluation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([r[:-1] + [f"{r[-1]:.4f}"] for r in eval_rows])
    with open(os.path.join(OUT, "evaluation.md"), "w") as f:
        f.write("| " + " | ".join(head) + " |\n|" + " --- |" * len(head) + "\n")
        for r in eval_rows:
            f.write("| " + " | ".join(map(str, r[:-1])) + f" | {r[-1]:+.4f} |\n")
    with open(os.path.join(OUT, "cutoffs.txt"), "w") as f:
        f.write(f"Games stopped by the 100-action safety limit: {len(cut_log)}\n")
        for seed, eps, g in cut_log:
            f.write(f"training seed {seed}, epsilon {eps}, game {g}\n")
        f.write("Evaluation cut-offs are in evaluation.csv (column Cut-offs).\n")
    plot(curves, eval_rows)


def plot(curves, eval_rows):
    """Left two panels: training (blocks of 1 000, exploration on). Right panel: frozen evaluation."""
    colors = {11: "#257de0", 22: "#f47230", 33: "#00b894"}       # один цвет на seed во всех панелях
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, gridspec_kw={"width_ratios": [5, 5, 2.4]})
    x = np.arange(1, N_TRAIN // BLOCK + 1)
    base = [r[-1] for r in eval_rows if r[1].startswith("fixed")]
    for ax, eps in zip(axes[:2], EPSILONS):
        for seed in TRAIN_SEEDS:
            ax.plot(x, curves[(seed, eps)], color=colors[seed], lw=2, label=f"seed {seed}")
        ax.axhline(np.mean(base), color="#777777", lw=1.5, ls="--")
        ax.text(1, np.mean(base) + 0.008, f"fixed baseline (evaluation mean {np.mean(base):+.3f})", fontsize=8.5, color="#555555")
        ax.set_title(f"Training, epsilon {eps}", fontsize=11, loc="left")
        ax.set_xlabel("training block (1 000 games each)")
        ax.set_xlim(0, x[-1] + 1)
    labels = ["Q, eps 0.2", "Q, eps 0", "baseline"]
    for j, lab in enumerate(labels):
        for k, seed in enumerate(TRAIN_SEEDS):
            name = {0: "Q-learning greedy (trained eps 0.2)", 1: "Q-learning greedy (trained eps 0.0)",
                    2: "fixed baseline (hit below 20)"}[j]
            v = [r[-1] for r in eval_rows if r[0] == seed and r[1] == name][0]
            axes[2].plot(j + (k - 1) * 0.18, v, marker="o", ms=9, color=colors[seed], mec="white", mew=2, ls="none")
    axes[2].set_xticks(range(3), labels, fontsize=9)
    axes[2].set_xlim(-0.6, 2.6)
    axes[2].set_title("Frozen evaluation\n(greedy, 10 000 games)", fontsize=11, loc="left")
    for ax in axes:
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("mean reward per game")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Blackjack Q-learning: training reward (exploration on) vs frozen greedy evaluation",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, "training_curve.png"), dpi=150)


if __name__ == "__main__":
    main()
