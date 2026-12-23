"""
Reference policies for the baseline ladder, all with the signature
``evaluate`` (rl/tasks.py) calls -- ``(si, ti, fired) -> (logits, value)`` --
so every rung is scored by exactly the same rollout and metrics as a learnt
agent.

    AlwaysStop     STOP at step 1. Right whenever the goal is unreachable, so
                   its score IS the base rate a result has to beat. It is also
                   the failure mode both DQN and PPO collapse to untrained.
    WildTypePath   replay the wild-type optimal path, ignoring the
                   perturbation entirely, and never STOP. The complement of
                   AlwaysStop: right whenever the goal is still reachable by
                   the unperturbed route. Reported together the two bracket
                   the task -- a method that beats neither has learnt nothing.
    RandomAction   uniform over every action, including STOP. The floor.
    RandomLegal    uniform over the actions that can fire now (ORACLE: it
                   reads env.enabled()). Not a baseline a method competes
                   with; it measures how much of the task is the enabling
                   rule rather than the search.
    StopOrReplay   perfect reachability, wild-type routing (ORACLE): STOP
                   when the goal really is unreachable, otherwise replay the
                   wild-type route. The no-search ceiling -- it is right
                   wherever the answer is "stop" or "the usual way", and
                   wrong wherever the route itself has to change. On the
                   reroute task that is 2/3 by construction, so it is the
                   number a policy has to beat to have shown it routes
                   rather than classifies.
    Oracle         a shortest path to the goal, or STOP when unreachable
                   (ORACLE). The ceiling: scores 1.0 correct, 0 regret.

The two marked ORACLE use ground truth the agent never sees. They are
reference lines, not competitors, and are labelled as such wherever reported.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from .env import CascadeEnv
from .q_learning import need_graph, shortest_fire_path

NEG = -1e9


def _logits(n_actions: int, a: int) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.full((1, n_actions), NEG)
    out[0, a] = 1.0
    return out, torch.zeros(1)


class _Policy:
    """Holds the env so a rollout can be read back; stateless otherwise."""

    oracle = False

    def __init__(self, env: CascadeEnv):
        self.env = env

    def act(self, scenario: int, goal: int, fired: frozenset) -> int:
        """``goal`` is the goal's **reaction index** -- that is what
        ``greedy_rollout`` passes as ``ti`` (it hands the model ``env.target``,
        not the position in ``env.targets``)."""
        raise NotImplementedError

    def __call__(self, si, ti, fired, **kw):
        s, goal = int(si[0]), int(ti[0])
        f = frozenset(np.flatnonzero(np.asarray(fired[0], dtype=bool)).tolist())
        return _logits(self.env.n_actions, self.act(s, goal, f))


class AlwaysStop(_Policy):
    def act(self, scenario, goal, fired):
        return self.env.STOP


class RandomAction(_Policy):
    def __init__(self, env, seed: int = 0):
        super().__init__(env)
        self.rng = random.Random(seed)

    def act(self, scenario, goal, fired):
        return self.rng.randrange(self.env.n_actions)


class RandomLegal(_Policy):
    """ORACLE: samples from env.enabled()."""

    oracle = True

    def __init__(self, env, seed: int = 0):
        super().__init__(env)
        self.rng = random.Random(seed)

    def act(self, scenario, goal, fired):
        opts = sorted(self.env.enabled(fired, self.env.scenarios[scenario]))
        return self.rng.choice(opts + [self.env.STOP]) if opts else self.env.STOP


class WildTypePath(_Policy):
    """Replay the wild-type optimal path for this goal, skipping whatever has
    already fired, and never STOP. Knows nothing about the perturbation, so
    under one that cuts the route it walks into invalid actions -- which is
    the point: it is what 'ignore the perturbation' actually costs."""

    def __init__(self, env: CascadeEnv, wt_scenario: int = 0):
        super().__init__(env)
        self.wt = wt_scenario
        self._path: dict[int, list[int]] = {}

    def path(self, goal: int) -> list[int]:
        if goal not in self._path:
            self._path[goal] = shortest_fire_path(self.env, self.wt, goal) or []
        return self._path[goal]

    def act(self, scenario, goal, fired):
        for a in self.path(goal):
            if a not in fired:
                return a
        return self.env.STOP


class Oracle(_Policy):
    """ORACLE: the optimum -- a shortest path when the goal is reachable in
    this scenario, STOP when it is not."""

    oracle = True

    def act(self, scenario, goal, fired):
        p = shortest_fire_path(self.env, scenario, goal, fired)
        return p[0] if p else self.env.STOP


class StopOrReplay(_Policy):
    """ORACLE: the reachability answer for free, the route from the wild type.
    Separates the two halves of the task -- a score above this one can only
    come from finding a route that is not the wild-type route."""

    oracle = True

    def __init__(self, env: CascadeEnv, wt_scenario: int = 0):
        super().__init__(env)
        self._wt = WildTypePath(env, wt_scenario)

    def act(self, scenario, goal, fired):
        if goal not in self.env.scenarios[scenario].can_fire:
            return self.env.STOP
        return self._wt.act(scenario, goal, fired)


class ReachabilityProbe(_Policy):
    """Turns a one-shot reachable?-classifier into a policy, so a model that
    only answers 'can the goal still be reached' can be scored on the same
    rollout: it decides STOP, and an oracle path is walked when it says yes.
    Isolates the STOP decision from the search -- any gap to Oracle is the
    classifier's error, nothing else.

    ``predict(scenario, goal) -> bool``."""

    oracle = True

    def __init__(self, env: CascadeEnv, predict, wt_scenario: int = 0):
        super().__init__(env)
        self.predict = predict
        self._wt = WildTypePath(env, wt_scenario)

    def act(self, scenario, goal, fired):
        if not self.predict(scenario, goal):
            return self.env.STOP
        p = shortest_fire_path(self.env, scenario, goal, fired)
        if p:
            return p[0]
        # it believes the goal is reachable when it is not, so it has to try:
        # falling back to STOP here would let the oracle rescue every false
        # positive and the rollout score would flatter the classifier.
        return self._wt.act(scenario, goal, fired)


def trivial_policies(env: CascadeEnv, seed: int = 0, include_oracles: bool = True) -> dict[str, _Policy]:
    out: dict[str, _Policy] = {
        "always_stop": AlwaysStop(env),
        "wild_type_path": WildTypePath(env),
        "random_action": RandomAction(env, seed),
    }
    if include_oracles:
        out["random_legal (oracle)"] = RandomLegal(env, seed)
        out["stop_or_wild_type (oracle)"] = StopOrReplay(env)
        out["oracle"] = Oracle(env)
    return out


def reachable_labels(env: CascadeEnv, pairs) -> np.ndarray:
    """Ground truth for the one-shot task: is the goal reachable in this
    scenario? Also the label AlwaysStop is scored against."""
    return np.array([env.targets[g] in env.scenarios[s].can_fire for s, g in pairs], dtype=bool)


def need_depth(env: CascadeEnv, goal_reaction: int) -> set[int]:
    """Reactions that can help reach ``goal_reaction`` (its ancestors and
    itself): the only actions an optimal trajectory ever takes."""
    import networkx as nx
    return {goal_reaction} | nx.ancestors(need_graph(env), goal_reaction)


__all__ = ["AlwaysStop", "Oracle", "RandomAction", "RandomLegal", "ReachabilityProbe", "StopOrReplay", "WildTypePath",
           "need_depth", "reachable_labels", "trivial_policies"]
