"""Part C: replay EXACTLY the supplied paper histories with the four learners.

Usage:  python paper_replay.py
Reads:  data/paper-games.csv, data/states.csv
Writes: outputs/paper-replay/replay_output.txt   (everything printed below)
        outputs/paper-replay/comparison.csv / comparison.md   (paper vs program)

Параметры как на бумаге: gamma = 1, alpha = 0.1, таблицы с нуля,
2 прохода модели (sweeps), 1 проход Monte Carlo, 2 прохода TD и Q-learning.
"""
import csv
import os
from fractions import Fraction as Fr

from learners import END, STICK, HIT, ACTION_NAMES, ModelBasedLearner, EveryVisitMC, TD0, QLearner, fixed_policy

OUT = os.path.join("outputs", "paper-replay")
ALPHA, GAMMA = 0.1, 1.0


def load():
    """Labels -> observation tuples, and the games as lists of (s, a, r, s2)."""
    label_to_state = {}
    with open("data/states.csv") as f:
        for row in csv.DictReader(f):
            label_to_state[row["label"]] = (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
    games = {}
    with open("data/paper-games.csv") as f:
        for row in csv.DictReader(f):
            s = label_to_state[row["state"]]
            s2 = END if row["next_state"] == "END" else label_to_state[row["next_state"]]
            games.setdefault(int(row["game"]), []).append((s, int(row["action"]), float(row["reward"]), s2))
    for g in games.values():                       # проверка: шаги идут по порядку и игра заканчивается END
        assert g[-1][3] == END
    return label_to_state, [games[k] for k in sorted(games)]


# ------------------------------------------------------------------ paper values (what I wrote by hand)
# Значения из тетради. Дроби записаны как дроби (2/3, −1/3), десятичные — как на бумаге.
PAPER = {
    ("model", "N(A,hit)"): 3, ("model", "N(B,stick)"): 2, ("model", "N(C,hit)"): 1,
    ("model", "N(D,hit)"): 1, ("model", "N(E,stick)"): 1,
    ("model", "T(A,hit,B)"): Fr(2, 3), ("model", "T(A,hit,END)"): Fr(1, 3), ("model", "T(B,stick,END)"): 1,
    ("model", "T(C,hit,D)"): 1, ("model", "T(D,hit,E)"): 1, ("model", "T(E,stick,END)"): 1,
    ("model", "R(A,hit,B)"): 0, ("model", "R(A,hit,END)"): -1, ("model", "R(B,stick,END)"): 0,
    ("model", "R(C,hit,D)"): 0, ("model", "R(D,hit,E)"): 0, ("model", "R(E,stick,END)"): 0,
}
for k in (1, 2):
    PAPER.update({("model", f"V{k}({x})"): v for x, v in zip("ABCDE", [Fr(-1, 3), 0, 0, 0, 0])})
PAPER.update({("MC", f"G{g} return({x})"): v for g, x, v in
              [(1, "A", 1), (1, "B", 1), (2, "A", -1), (3, "C", 0), (3, "D", 0), (3, "E", 0), (4, "A", -1), (4, "B", -1)]})
PAPER.update({("MC", f"n({x})"): n for x, n in zip("ABCDE", [3, 2, 1, 1, 1])})
PAPER.update({("MC", f"V({x})"): v for x, v in zip("ABCDE", [Fr(-1, 3), 0, 0, 0, 0])})
TD_PAPER = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,                       # проход 1, новое значение после каждого шага
            -0.073, 0.091, -0.1657, 0, 0, 0, -0.14003, -0.0181]          # проход 2
Q_PAPER = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
           -0.072, 0.091, -0.1648, 0, 0, 0, -0.13922, -0.0181]
PAPER.update({("TD", f"final V({x})"): v for x, v in zip("ABCDE", [-0.14003, -0.0181, 0, 0, 0])})
PAPER.update({("Q", f"final Q({x},{a})"): v for (x, a), v in {
    ("A", "stick"): 0, ("A", "hit"): -0.13922, ("B", "stick"): -0.0181, ("B", "hit"): 0,
    ("C", "stick"): 0, ("C", "hit"): 0, ("D", "stick"): 0, ("D", "hit"): 0,
    ("E", "stick"): 0, ("E", "hit"): 0}.items()})


def main():
    os.makedirs(OUT, exist_ok=True)
    label_to_state, games = load()
    lab = {v: k for k, v in label_to_state.items()}
    lab[END] = "END"
    L = lambda s: lab[s]
    lines, prog, order = [], {}, []        # prog: программные значения для сравнения

    def say(text=""):
        print(text)
        lines.append(text)

    def put(method, key, value, step=""):
        prog[(method, key)] = (value, step)
        order.append((method, key))

    say("HW7 Part C — replay of the supplied paper histories")
    say(f"gamma = {GAMMA}, alpha = {ALPHA}, tables start at 0, END has continuation 0")
    say("States: " + ", ".join(f"{k} = {v}" for k, v in label_to_state.items()))
    say("Fixed policy: hit below 20, stick at 20 or 21 -> " +
        ", ".join(f"{k}: {ACTION_NAMES[fixed_policy(v)]}" for k, v in label_to_state.items()))

    # ---------------- 1) model-based
    say("\n=== 1) Model-based learning ===")
    mb = ModelBasedLearner()
    for g in games:
        for s, a, r, s2 in g:
            mb.observe(s, a, r, s2)
    model = mb.model()
    say("Counts and learned model (observed (s, a, s') triples):")
    for (s, a), outs in sorted(model.items(), key=lambda kv: (L(kv[0][0]), kv[0][1])):
        put("model", f"N({L(s)},{ACTION_NAMES[a]})", mb.n_sa[(s, a)], "counts")
        for s2, p, r, n in sorted(outs, key=lambda o: L(o[0])):
            say(f"  ({L(s)}, {ACTION_NAMES[a]:5}) -> {L(s2):3}  count {n}/{mb.n_sa[(s, a)]}  "
                f"T = {p:.6f}  mean R = {r:+.6f}")
            put("model", f"T({L(s)},{ACTION_NAMES[a]},{L(s2)})", p, "model")
            put("model", f"R({L(s)},{ACTION_NAMES[a]},{L(s2)})", r, "model")
    unobserved = [f"({L(s)}, {ACTION_NAMES[a]})" for s in label_to_state.values()
                  for a in (STICK, HIT) if (s, a) not in model]
    say("Unobserved pairs (no estimate): " + ", ".join(unobserved))
    ev = mb.evaluate(fixed_policy, gamma=GAMMA, fixed_sweeps=2)
    for k, V in enumerate(ev["history"], start=1):
        say(f"  V{k}: " + "  ".join(f"{x} = {V[label_to_state[x]]:+.6f}" for x in "ABCDE"))
        for x in "ABCDE":
            put("model", f"V{k}({x})", V[label_to_state[x]], f"sweep {k}")

    # ---------------- 2) every-visit Monte Carlo
    say("\n=== 2) Direct evaluation (every-visit Monte Carlo), one pass ===")
    mc = EveryVisitMC(gamma=GAMMA)
    for gi, g in enumerate(games, start=1):
        rets = mc.observe_episode(g)
        say(f"  game {gi}: " + ", ".join(f"{L(s)} return {G:+.0f}" for s, G in rets))
        for s, G in rets:
            put("MC", f"G{gi} return({L(s)})", G, f"game {gi}")
    for x in "ABCDE":
        s = label_to_state[x]
        say(f"  {x}: returns sum {mc.ret_sum[s]:+.0f}, n = {mc.n[s]}, average = {mc.value(s):+.6f}")
        put("MC", f"n({x})", mc.n[s], "count")
        put("MC", f"V({x})", mc.value(s), "average")

    # ---------------- 3) TD(0)
    say("\n=== 3) TD(0), two passes over games 1-4, values kept between games ===")
    td = TD0(alpha=ALPHA, gamma=GAMMA)
    u = 0
    for p in (1, 2):
        say(f"  pass {p}:   transition      old        r     V(s')     target      new")
        for gi, g in enumerate(games, start=1):
            for s, a, r, s2 in g:
                d = td.update(s, r, s2)
                say(f"    game {gi}  {L(s)} -> {L(s2):3}   {d['old']:+.5f}  {r:+.0f}   {d['succ']:+.5f}  "
                    f"{d['target']:+.5f}  {d['new']:+.5f}")
                put("TD", f"update {u + 1}: V({L(s)}) new", d["new"], f"pass {p}, game {gi}")
                u += 1
        say(f"  after pass {p}: " + "  ".join(f"{x} = {td.V[label_to_state[x]]:+.5f}" for x in "ABCDE"))
    for x in "ABCDE":
        put("TD", f"final V({x})", td.V[label_to_state[x]], "after pass 2")

    # ---------------- 4) Q-learning
    say("\n=== 4) Q-learning, fresh zero table, two passes, max over stick AND hit ===")
    ql = QLearner(alpha=ALPHA, gamma=GAMMA)
    u = 0
    for p in (1, 2):
        say(f"  pass {p}:   pair            old        r     maxQ(s')   target      new")
        for gi, g in enumerate(games, start=1):
            for s, a, r, s2 in g:
                d = ql.update(s, a, r, s2)
                say(f"    game {gi}  Q({L(s)},{ACTION_NAMES[a]:5})  {d['old']:+.5f}  {r:+.0f}   {d['max_next']:+.5f}  "
                    f"{d['target']:+.5f}  {d['new']:+.5f}")
                put("Q", f"update {u + 1}: Q({L(s)},{ACTION_NAMES[a]}) new", d["new"], f"pass {p}, game {gi}")
                u += 1
    say("  final Q-table:      stick        hit     greedy")
    for x in "ABCDE":
        s = label_to_state[x]
        qs, qh = ql.Q[(s, STICK)], ql.Q[(s, HIT)]
        greedy = "tie" if qs == qh else ("stick" if qs > qh else "hit")
        untried = [ACTION_NAMES[a] for a in (STICK, HIT) if ql.N[(s, a)] == 0]
        say(f"    {x}:  {qs:+.5f}  {qh:+.5f}   {greedy:5}  (untried: {', '.join(untried) or '-'})")
        put("Q", f"final Q({x},stick)", qs, "after pass 2")
        put("Q", f"final Q({x},hit)", qh, "after pass 2")

    # ---------------- paper vs program
    for i, v in enumerate(TD_PAPER):
        PAPER[("TD", [k for m, k in order if m == "TD" and k.startswith(f"update {i + 1}:")][0])] = v
    for i, v in enumerate(Q_PAPER):
        PAPER[("Q", [k for m, k in order if m == "Q" and k.startswith(f"update {i + 1}:")][0])] = v
    rows = []
    for key in order:
        value, step = prog[key]
        paper = PAPER[key]
        diff = value - float(paper)
        rows.append(dict(method=key[0], item=key[1], step=step, paper=fmt(paper), program=repr(value),
                         difference=f"{diff:.2e}" if diff else "0"))
    worst = max(abs(float(r["difference"])) for r in rows)
    say(f"\nPaper vs program: {len(rows)} values compared, largest |difference| = {worst:.2e}")
    with open(os.path.join(OUT, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "comparison.md"), "w") as f:
        f.write("| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            f.write(f"| {r['method']} | {r['item']} | {r['step']} | {r['paper']} | {r['program']} | {r['difference']} |\n")
    with open(os.path.join(OUT, "replay_output.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def fmt(x):
    return f"{x.numerator}/{x.denominator}" if isinstance(x, Fr) and x.denominator != 1 else str(x)


if __name__ == "__main__":
    main()
