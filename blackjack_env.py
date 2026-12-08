"""Gymnasium side of HW7: plays games and turns them into learner transitions.

The learners never see this module's environment object — only (s, a, r, s2) built
from what reset()/step() return. Hidden dealer card / internal state are never read.
"""
import gymnasium as gym

from learners import END

MAX_ACTIONS = 100            # предохранитель: не больше 100 действий игрока за игру


def make_env():
    """Blackjack-v1 with the settings required by the assignment."""
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_to_state(obs):
    """Gymnasium observation -> plain tuple (player_sum, dealer_showing, usable_ace as 0/1)."""
    p, d, ace = obs
    return (int(p), int(d), int(ace))


def play_game(env, choose_action, seed=None, on_transition=None):
    """Play ONE game. seed is passed only to the first reset of a run (later resets continue the RNG).

    choose_action(state) -> 0/1. on_transition(s, a, r, s2) is called right after every step
    (Q-learning updates there, before the next action is chosen). Returns dict:
        steps: list of dicts (step, obs, action, reward, next_obs, terminal) for the log
        transitions: [(s, a, r, s2)] with s2 = END on the terminal step (for the learners)
        reward: total reward, cutoff: True if the 100-action safety limit stopped the game
    """
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    s = obs_to_state(obs)
    steps, transitions, total = [], [], 0.0
    for t in range(1, MAX_ACTIONS + 1):
        a = choose_action(s)
        obs2, r, terminated, truncated, _ = env.step(a)
        s2_obs = obs_to_state(obs2)
        done = terminated or truncated
        s2 = END if terminated else s2_obs        # конец игры -> END, даже если Gymnasium вернул наблюдение
        steps.append(dict(step=t, obs=s, action=a, reward=r, next_obs=s2_obs, terminal=terminated))
        transitions.append((s, a, r, s2))
        if on_transition is not None:
            on_transition(s, a, r, s2)             # обучение сразу после шага
        total += r
        if done:
            return dict(steps=steps, transitions=transitions, reward=total, cutoff=not terminated)
        s = s2_obs
    return dict(steps=steps, transitions=transitions, reward=total, cutoff=True)


def outcome(game):
    if game["cutoff"]:
        return "cutoff"
    return {1.0: "win", -1.0: "loss", 0.0: "draw"}[game["reward"]]
