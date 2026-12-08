"""Four tabular learners for HW7 (no Gymnasium inside — they only see transitions).

A transition is (s, a, r, s2):
    s   — observation tuple (player_sum, dealer_showing, usable_ace) or a paper label
    a   — 0 = stick, 1 = hit
    r   — reward of this step
    s2  — next observation, or END when the game is over

Методы:
    ModelBasedLearner — считает переходы, строит модель T и R, потом оценивает политику по модели
    EveryVisitMC      — прямая оценка: среднее всех возвратов (сумм наград до конца игры)
    TD0               — после каждого шага сдвигает V(s) на 10% к цели r + V(s')
    QLearner          — то же, но для пар (состояние, действие) и с max по обоим действиям
"""
from collections import Counter, defaultdict

END = "END"                 # терминальная метка: продолжение = 0, это не игровое состояние
STICK, HIT = 0, 1           # номера действий как в Gymnasium
ACTIONS = (STICK, HIT)
ACTION_NAMES = {STICK: "stick", HIT: "hit"}


def fixed_policy(state):
    """Baseline for Parts B–D: hit below 20, stick at 20 or 21 (state = (sum, dealer, ace))."""
    return HIT if state[0] < 20 else STICK


# ---------------------------------------------------------------- model-based
class ModelBasedLearner:
    """Counts outcomes of (s, a) and learns T(s,a,s') and mean R(s,a,s') from them."""

    def __init__(self):
        self.n_sa = Counter()               # сколько раз сделали действие a в s
        self.n_sas = Counter()              # сколько раз из (s, a) попали в s'
        self.r_sum = defaultdict(float)     # сумма наград для (s, a, s')
        self.seen = set()                   # все встреченные нетерминальные состояния

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.r_sum[(s, a, s2)] += r
        self.seen.add(s)
        if s2 != END:
            self.seen.add(s2)

    def model(self):
        """{(s, a): [(s2, T, mean R, count), ...]} for every OBSERVED pair only."""
        out = defaultdict(list)
        for (s, a, s2), n in self.n_sas.items():
            out[(s, a)].append((s2, n / self.n_sa[(s, a)], self.r_sum[(s, a, s2)] / n, n))
        return dict(out)

    def evaluate(self, policy, gamma=1.0, tol=1e-6, max_sweeps=10_000, fixed_sweeps=None):
        """Synchronous policy evaluation on the learned model (no max over actions).

        * missing: seen state whose policy action was never observed -> no estimate;
        * affected: an evaluable state that can reach a missing state through the model
          -> also no estimate (we do not invent the successor's value).
        Returns dict with V (None = no estimate), sweeps, delta, converged, history, missing, affected.
        """
        model = self.model()
        missing = {s for s in self.seen if (s, policy(s)) not in model}
        affected = set()
        changed = True
        while changed:                       # распространяем «нет данных» назад по модели
            changed = False
            for s in self.seen - missing - affected:
                if any(s2 != END and (s2 in missing or s2 in affected)
                       for s2, _, _, _ in model[(s, policy(s))]):
                    affected.add(s)
                    changed = True
        ok = sorted(self.seen - missing - affected, key=str)

        V = {s: 0.0 for s in ok}             # V0 = 0
        history = []
        sweeps, delta, converged = 0, float("inf"), False
        limit = fixed_sweeps if fixed_sweeps is not None else max_sweeps
        while sweeps < limit:
            new_V = {}
            for s in ok:                     # синхронно: считаем только по прошлому V
                new_V[s] = sum(p * (r + gamma * (0.0 if s2 == END else V[s2]))
                               for s2, p, r, _ in model[(s, policy(s))])
            delta = max((abs(new_V[s] - V[s]) for s in ok), default=0.0)
            V = new_V
            sweeps += 1
            history.append(dict(V))
            if fixed_sweeps is None and delta < tol:
                converged = True
                break
        values = {s: V.get(s) for s in self.seen}   # None для missing / affected
        return dict(V=values, sweeps=sweeps, delta=delta, converged=converged,
                    history=history, missing=missing, affected=affected)


# ---------------------------------------------------------------- Monte Carlo
class EveryVisitMC:
    """Direct evaluation: average of all observed returns, every visit counts."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.ret_sum = defaultdict(float)
        self.n = Counter()

    def observe_episode(self, transitions):
        """transitions = [(s, a, r, s2), ...] of ONE complete game. Returns [(s, G), ...] in order."""
        G, out = 0.0, []
        for s, a, r, s2 in reversed(transitions):   # возврат считаем с конца игры
            G = r + self.gamma * G
            out.append((s, G))
        out.reverse()
        for s, G in out:
            self.ret_sum[s] += G
            self.n[s] += 1
        return out

    def value(self, s):
        return self.ret_sum[s] / self.n[s] if self.n[s] else None   # None = не было ни одного визита


# ---------------------------------------------------------------- TD(0)
class TD0:
    """V(s) <- V(s) + alpha * (r + gamma * V(s') - V(s)), update right after each transition."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)          # таблица начинается с нулей
        self.visits = Counter()

    def update(self, s, r, s2):
        old = self.V[s]
        succ = 0.0 if s2 == END else self.V[s2]      # после конца игры продолжения нет
        target = r + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.V[s] = new
        self.visits[s] += 1
        return dict(state=s, old=old, reward=r, next=s2, succ=succ, target=target, new=new)

    def value(self, s):
        return self.V[s] if self.visits[s] else None    # непосещённое состояние — не оценка


# ---------------------------------------------------------------- Q-learning
class QLearner:
    """Q(s,a) <- Q + alpha * (r + gamma * max_a' Q(s',a') - Q); max over BOTH actions."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(float)          # непробованные действия = 0 (только старт, не знание)
        self.N = Counter()                   # сколько раз обновляли пару (s, a)

    def max_q(self, s):
        return 0.0 if s == END else max(self.Q[(s, b)] for b in ACTIONS)

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        succ = self.max_q(s2)
        target = r + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.Q[(s, a)] = new
        self.N[(s, a)] += 1
        return dict(state=s, action=a, old=old, reward=r, next=s2, max_next=succ, target=target, new=new)

    def greedy_actions(self, s):
        """All actions with the largest Q (exact ties)."""
        best = max(self.Q[(s, b)] for b in ACTIONS)
        return [b for b in ACTIONS if self.Q[(s, b)] == best]

    def act(self, s, epsilon, rng):
        """Epsilon-greedy: with prob. epsilon a uniform action, otherwise greedy with seeded random tie-break."""
        if epsilon > 0 and rng.random() < epsilon:     # при epsilon = 0 этой ветки нет совсем
            return int(rng.integers(0, 2))
        ties = self.greedy_actions(s)
        return ties[0] if len(ties) == 1 else int(rng.choice(ties))
