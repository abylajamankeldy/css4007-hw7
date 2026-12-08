"""Part D (first half): evaluate the fixed policy (hit below 20) from simulated games.

Usage:  python part_d_fixed.py
Writes: outputs/fixed-policy/logs/games_seed{11,22,33}.csv   one row per player action
        outputs/fixed-policy/values.csv                      all estimates, long format
        outputs/fixed-policy/tables_seed{11,22,33}.md        value + visit grids, by usable ace
        outputs/fixed-policy/model_convergence.md            sweeps / missing / affected per checkpoint
        outputs/fixed-policy/compare_states.md               chosen frequent and rare states

Для каждого seed: 10 000 игр, seed передаётся только в первый reset.
Одни и те же сохранённые игры в одном порядке кормим трём методам:
модели (оценка фиксированной политики), Monte Carlo и TD(0). Снимки после 100, 1000, 10 000 игр.
"""
import csv
import os

from blackjack_env import make_env, play_game
from learners import END, ModelBasedLearner, EveryVisitMC, TD0, fixed_policy
from tables import grid, num, all_states

SEEDS = [11, 22, 33]
N_GAMES = 10_000
CHECKPOINTS = [100, 1_000, 10_000]
OUT = os.path.join("outputs", "fixed-policy")
METHODS = ("model", "MC", "TD")

# состояния для сравнения методов (выбраны по числу визитов в логах: частые и редкие)
FREQUENT = [(20, 10, 0), (18, 10, 0), (16, 10, 0), (13, 10, 0)]
RARE = [(12, 1, 1), (12, 4, 1), (19, 6, 1), (4, 7, 0)]


def collect(seed):
    """10 000 fixed-policy games for one seed; env seeded only at the first reset."""
    env = make_env()
    games = [play_game(env, fixed_policy, seed=seed if i == 0 else None) for i in range(N_GAMES)]
    env.close()
    path = os.path.join(OUT, "logs", f"games_seed{seed}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action", "reward",
                    "next_player_sum", "next_dealer_showing", "next_usable_ace", "terminal", "learner_next_state"])
        for gi, g in enumerate(games, start=1):
            for st, (_, _, _, s2) in zip(g["steps"], g["transitions"]):
                w.writerow([seed, gi, st["step"], *st["obs"], st["action"], int(st["reward"]), *st["next_obs"],
                            int(st["terminal"]), "END" if s2 == END else f"{s2[0]}-{s2[1]}-{s2[2]}"])
    return games


def snapshot(mb, mc, td):
    ev = mb.evaluate(fixed_policy, tol=1e-6, max_sweeps=10_000)
    est = {}
    for s in all_states():
        est[s] = dict(model=ev["V"].get(s), MC=mc.value(s), TD=td.value(s), visits=mc.n[s],
                      status="missing (never visited)" if mc.n[s] == 0 else
                             "affected (missing successor)" if s in ev["affected"] else
                             "missing (policy action unobserved)" if s in ev["missing"] else "observed")
    return est, ev


def main():
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    value_rows, conv_rows, snaps = [], [], {}
    for seed in SEEDS:
        games = collect(seed)
        mb, mc, td = ModelBasedLearner(), EveryVisitMC(), TD0(alpha=0.1, gamma=1.0)
        cutoffs = 0
        for gi, g in enumerate(games, start=1):
            if g["cutoff"]:                # неполная игра: не результат и не полный возврат — исключаем
                cutoffs += 1
            else:
                for s, a, r, s2 in g["transitions"]:
                    mb.observe(s, a, r, s2)
                    td.update(s, r, s2)
                mc.observe_episode(g["transitions"])
            if gi in CHECKPOINTS:
                est, ev = snapshot(mb, mc, td)
                snaps[(seed, gi)] = est
                visited = sum(1 for e in est.values() if e["visits"])
                observed_pairs = len(mb.n_sa)          # пары (s, a), которые реально встречались
                conv_rows.append([seed, gi, ev["sweeps"], f"{ev['delta']:.2e}", "yes" if ev["converged"] else "NO",
                                  visited, 280 - visited, observed_pairs, 2 * 280 - observed_pairs,
                                  len(ev["missing"]), len(ev["affected"]), cutoffs])
                for s, e in est.items():
                    value_rows.append([seed, gi, *s, e["visits"], *(("" if e[m] is None else repr(e[m])) for m in METHODS),
                                       e["status"]])
        wins = sum(g["reward"] == 1 for g in games)
        print(f"seed {seed}: {N_GAMES} games, {sum(len(g['steps']) for g in games)} actions, "
              f"wins {wins}, mean reward {sum(g['reward'] for g in games) / N_GAMES:+.4f}, cut-offs {cutoffs}")

    with open(os.path.join(OUT, "values.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "games", "player_sum", "dealer_showing", "usable_ace", "visits",
                    "model_based", "monte_carlo", "td0", "status"])
        w.writerows(value_rows)

    with open(os.path.join(OUT, "model_convergence.md"), "w") as f:
        f.write("| Seed | Games | Sweeps | Last max change | Converged (< 1e-6) | Visited states (of 280) | "
                "Never visited | Observed (s,a) pairs | Unobserved (s,a) pairs (of 560) | "
                "Visited but policy action unobserved | Affected by missing successor | Cut-offs excluded |\n")
        f.write("|" + " --- |" * 12 + "\n")
        for r in conv_rows:
            f.write("| " + " | ".join(map(str, r)) + " |\n")

    for seed in SEEDS:
        lines = [f"# Fixed policy (hit below 20) — seed {seed}", "",
                 "Values are estimates of V(s) under the fixed policy; `—` = no estimate (state never visited).",
                 "Visit counts are every-visit counts (the same for all three methods).", ""]
        for n in CHECKPOINTS:
            est = snaps[(seed, n)]
            lines += [f"## After {n} games", ""]
            for ace in (0, 1):
                lines += grid(f"Visits after {n} games", lambda s: str(est[s]["visits"]) if est[s]["visits"] else "·", ace)
                for m, name in (("model", "Model-based"), ("MC", "Every-visit Monte Carlo"), ("TD", "TD(0), alpha 0.1")):
                    lines += grid(f"{name} after {n} games", lambda s, m=m: num(est[s][m], 2), ace)
        with open(os.path.join(OUT, f"tables_seed{seed}.md"), "w") as f:
            f.write("\n".join(lines))

    with open(os.path.join(OUT, "compare_states.md"), "w") as f:
        f.write("# Method comparison at chosen states\n\n")
        for kind, states in (("Frequently visited", FREQUENT), ("Rarely visited", RARE)):
            f.write(f"## {kind}\n\n| State (sum, dealer, ace) | Seed | Games | Visits | Model-based | Monte Carlo | TD(0) |\n")
            f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
            for s in states:
                for seed in SEEDS:
                    for n in CHECKPOINTS:
                        e = snaps[(seed, n)][s]
                        f.write(f"| {s} | {seed} | {n} | {e['visits']} | {num(e['model'])} | {num(e['MC'])} | {num(e['TD'])} |\n")
            f.write("\n")
    print("model convergence:")
    for r in conv_rows:
        print("  ", r)


if __name__ == "__main__":
    main()
