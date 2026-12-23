"""
A cascade as a step-by-step RL environment.

The cascade's reactions are the actions (event nodes, so a reaction fires
atomically: all its inputs, one step). The state is which reactions have
fired so far, under a scenario (knockouts / cell context / variants, as in
``reactome_graphs.propagate.scenario``). Ground truth comes from
``propagate``: a reaction can fire only if its scenario status is
``fires`` and, per need, one of its producers has already fired (the
starting material is there from the start). Inside a feedback loop a need
from another loop member counts as met, since a loop runs once entered.

Actions are the reactions plus STOP (the last index). Rewards
(``REWARDS[mode]``, or pass a dict):

    fire       firing a reaction that can fire now
    repeat     choosing a reaction that already fired (nothing happens;
               -5 in goal mode: at -1 it cost the same as a fire and
               greedy GNN policies got stuck repeating, while -10 (used
               for every result before 2026-11-20) buys nothing over -5 --
               see rl/run_repeat.sh, where repeat endings disappear at -5)
    invalid    choosing one that can't fire now: not yet enabled, or
               absent / blocked / cut in this scenario. The state is
               unchanged; the agent is penalised, not masked, so it has to
               learn the enabling rule.
    goal       firing the target reaction (ends the episode)
    stop_right STOP when the target can't be reached in this scenario
    stop_wrong STOP when it can

    "dense": +10 / 0 / -10 per step, no target. Ends once everything that
             can fire has fired. Greedy is optimal here, so it is close to
             a contextual bandit: a sanity check, not the task.
    "goal":  reach the target. Each fire costs -1, the target is +100, and
             a wrong guess about reachability is -10/+10. The reward is
             delayed and under a perturbation STOP can be correct, so the
             agent has to know what is reachable in the current state.

    env = CascadeEnv(C, scenarios=[{}, {"genes": ["ZAP70"]}], targets=[nfkb], mode="goal")
    obs = env.reset(scenario=1)
    obs, reward, terminated, truncated, info = env.step(a)
"""

from __future__ import annotations

import random
import typing

import networkx as nx
import numpy as np

from reactome_graphs.cascades import step_graph
from reactome_graphs.propagate import (_ANY, FIRES, _healthy, agonist_effects, context_absent, knockout,
                                       requirements_by_need, scenario, variant_effects)

REWARDS = {
    "dense": {"fire": 10.0, "repeat": 0.0, "invalid": -10.0, "goal": 0.0, "stop_right": 0.0, "stop_wrong": -10.0},
    "goal": {"fire": -1.0, "repeat": -5.0, "invalid": -10.0, "goal": 100.0, "stop_right": 10.0, "stop_wrong": -10.0},
}


class _Scenario(typing.NamedTuple):
    spec: dict
    status: dict            # reaction -> fires / absent / blocked / cut
    can_fire: frozenset     # reaction indices whose status is fires
    forced: frozenset       # fire regardless of upstream (gain-of-function)


class CascadeEnv:
    """See the module docstring. ``scenarios``: keyword dicts for
    ``scenario`` (``{}`` is wild type). ``targets``: reactions to reach
    (``mode="goal"``); None means the cascade's last reactions.
    ``max_steps``: truncation, default 3 x the number of reactions."""

    def __init__(self, C: nx.MultiDiGraph, scenarios: typing.Sequence[dict] = ({},),
                 targets: typing.Sequence[str] | None = None, mode: str | dict = "goal",
                 max_steps: int | None = None, seed: int | None = None):
        self.C = C
        H = _healthy(C)
        S = step_graph(H, keep=_ANY)
        self.reactions = sorted(S, key=lambda r: (C.nodes[r].get("step", 0), str(C.nodes[r].get("name", r)), r))
        self.index = {r: i for i, r in enumerate(self.reactions)}
        self.n = len(self.reactions)
        self.STOP = self.n
        self.n_actions = self.n + 1
        loop_of = {r: k for k, comp in enumerate(nx.strongly_connected_components(S)) for r in comp}
        # per reaction, per need: (producers, producers in the reaction's own loop)
        groups = requirements_by_need(C, S)
        self._needs = [[(frozenset(self.index[p] for p in ps),
                         frozenset(self.index[p] for p in ps if p != r and loop_of[p] == loop_of[r]))
                        for ps in groups[r].values()]
                       for r in self.reactions]
        self.scenarios = [self._make(s) for s in scenarios]
        if targets is None:
            # last reactions: in a terminal strongly connected component
            # (a sink, or a loop the cascade ends in)
            cond = nx.condensation(S)
            ends = {r for c in cond if cond.out_degree(c) == 0 for r in cond.nodes[c]["members"]}
            targets = [r for r in self.reactions if r in ends]
        self.targets = [self.index[t] for t in targets]
        self.rewards = dict(REWARDS[mode]) if isinstance(mode, str) else dict(mode)
        self.mode = mode if isinstance(mode, str) else "custom"
        self.max_steps = max_steps or 3 * self.n
        self.rng = random.Random(seed)
        self.reset()

    def _make(self, spec: dict) -> _Scenario:
        # "detach" / "drugs" only change what the agent sees (graph_obs); "inhibit": genes a
        # drug inhibits, modelled as knocked out (but not flagged absent to the agent)
        spec = dict(spec)
        bio = {k: v for k, v in spec.items() if k not in ("detach", "detach_drugs", "drugs", "inhibit")}
        if spec.get("inhibit"):
            bio["genes"] = sorted(set(bio.get("genes", ())) | set(spec["inhibit"]))
        status = scenario(self.C, **bio)["status"]
        can = frozenset(self.index[r] for r, s in status.items() if s == FIRES and r in self.index)
        forced = set(spec.get("forced", ()))
        # ``enabled`` lets a forced reaction fire without its needs, so anything
        # that fires regardless of upstream has to be collected here too -- a
        # gain-of-function variant, and an agonist at a target.
        if spec.get("variants") is not None or spec.get("agonise"):
            absent = knockout(self.C, bio.get("genes", ())) if bio.get("genes") else set()
            if spec.get("context") is not None:
                absent |= context_absent(self.C, spec["context"])
            if spec.get("variants") is not None:
                v = spec["variants"]
                forced |= variant_effects(self.C, None if v == "all" else v, absent)["forced"]
            if spec.get("agonise"):
                forced |= agonist_effects(self.C, spec["agonise"], absent)["forced"]
        return _Scenario(spec, status, can, frozenset(self.index[r] for r in forced if r in self.index) & can)

    # --- ground truth -------------------------------------------------
    def enabled(self, fired: frozenset | None = None, sc: _Scenario | None = None) -> frozenset:
        """Reactions that can fire now (not yet fired)."""
        fired = self.fired if fired is None else fired
        sc = self.sc if sc is None else sc
        out = set()
        for i in sc.can_fire - fired:
            if i in sc.forced or all(ps & fired or loop & sc.can_fire for ps, loop in self._needs[i]):
                out.add(i)
        return frozenset(out)

    def reachable(self, target: int | None = None, sc: _Scenario | None = None) -> bool:
        sc = self.sc if sc is None else sc
        return (self.target if target is None else target) in sc.can_fire

    # --- gym-style API ------------------------------------------------
    def reset(self, scenario: int | None = None, target: int | None = None) -> dict:
        """``scenario`` / ``target``: indices into ``scenarios`` / ``targets``
        (random if None)."""
        self.si = self.rng.randrange(len(self.scenarios)) if scenario is None else scenario
        self.ti = self.rng.randrange(len(self.targets)) if target is None else target
        self.sc = self.scenarios[self.si]
        self.target = self.targets[self.ti]
        self.fired: frozenset = frozenset()
        self.t = 0
        return self.obs()

    def obs(self) -> dict:
        fired = np.zeros(self.n, dtype=bool)
        fired[list(self.fired)] = True
        return {"fired": fired, "scenario": self.si, "target": self.ti}

    def state_key(self) -> tuple:
        """Hashable state for tabular methods."""
        return (self.si, self.ti if self.mode != "dense" else None, self.fired)

    def step(self, a: int):
        R = self.rewards
        self.t += 1
        terminated, outcome = False, None
        if a == self.STOP:
            terminated = True
            right = not self.enabled() if self.mode == "dense" else not self.reachable()
            outcome = "stop_right" if right else "stop_wrong"
        elif a in self.fired:
            outcome = "repeat"
        elif a in self.enabled():
            self.fired = self.fired | {a}
            outcome = "fire"
            if self.mode != "dense" and a == self.target:
                outcome, terminated = "goal", True
            elif self.mode == "dense" and not self.enabled():
                terminated = True
        else:
            outcome = "invalid"
        reward = R[outcome] if outcome != "goal" else R["fire"] + R["goal"]
        truncated = not terminated and self.t >= self.max_steps
        return self.obs(), reward, terminated, truncated, {"outcome": outcome}

    def name(self, a: int) -> str:
        return "STOP" if a == self.STOP else str(self.C.nodes[self.reactions[a]].get("name", self.reactions[a]))


def find_reaction(C: nx.MultiDiGraph, prefix: str) -> str:
    """The healthy reaction whose name starts with ``prefix``."""
    return next(n for n, d in C.nodes(data=True)
                if d.get("kind") == "reaction" and not d.get("disease") and str(d.get("name", "")).startswith(prefix))


__all__ = ["REWARDS", "CascadeEnv", "find_reaction"]
