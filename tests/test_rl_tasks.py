"""
The goal-conditioned Task spine (rl/tasks.py): tasks are sets of
(scenario, goal) pairs, goals are chosen across depth tiers, and
``n_goals=0`` must reproduce the single-target behaviour every result
before the refactor used.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_rl_tasks.py -q
"""

import networkx as nx
import pytest

from rl.env import CascadeEnv
from rl.q_learning import fires_to, min_fires
from rl.tasks import Task, as_pairs, evaluate, make_task, tier_of, upstream


def _protein(G, n, gene, **kw):
    G.add_node(n, kind="entity", entity_type="protein", logic=None, gene=gene, location="cytosol", name=n, **kw)


def _reaction(G, n, step, ins, outs, catalyst=None):
    G.add_node(n, kind="reaction", logic="AND", name=n, step=step)
    for i in ins:
        G.add_edge(i, n, key="input")
    for o in outs:
        G.add_edge(n, o, key="output")
    if catalyst:
        G.add_edge(catalyst, n, key="catalyst")


@pytest.fixture
def chain():
    """R1 -> R2 -> R3 -> R4 (depths 1..4), plus R5 off to the side at depth 1.
    R1 is catalysed by K, so knocking out GK cuts everything downstream."""
    G = nx.MultiDiGraph()
    for n, g in [("A", "GA"), ("K", "GK"), ("B", "GB")]:
        _protein(G, n, g)
    for i, mods in enumerate([["p"], ["p", "p"], ["p", "p", "p"]], start=1):
        _protein(G, f"A{i}", "GA", modifications=mods)
    _protein(G, "B1", "GB", modifications=["p"])
    _reaction(G, "R1", 0, ["A"], ["A1"], catalyst="K")
    _reaction(G, "R2", 1, ["A1"], ["A2"])
    _reaction(G, "R3", 2, ["A2"], ["A3"])
    _reaction(G, "R4", 3, ["A3"], ["A1"])
    _reaction(G, "R5", 0, ["B"], ["B1"])
    for a, b in [("R1", "R2"), ("R2", "R3"), ("R3", "R4")]:
        G.add_edge(a, b, key="next_step", flow="direct")
    return G


# --- the primitive --------------------------------------------------------
def test_fires_to_measures_depth_without_registering_a_goal(chain):
    env = CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R4"], mode="goal")
    assert [fires_to(env, 0, env.index[f"R{i}"]) for i in (1, 2, 3, 4)] == [1, 2, 3, 4]
    assert fires_to(env, 0, env.index["R5"]) == 1
    assert env.targets == [env.index["R4"]]                      # unchanged by measuring
    assert all(fires_to(env, 1, env.index[f"R{i}"]) is None for i in (1, 2, 3, 4))
    assert fires_to(env, 1, env.index["R5"]) == 1                # the side branch survives


def test_min_fires_still_indexes_targets(chain):
    env = CascadeEnv(chain, targets=["R4"], mode="goal")
    assert min_fires(env, 0) == fires_to(env, 0, env.targets[0]) == 4


def test_need_graph_is_cached(chain):
    env = CascadeEnv(chain, targets=["R4"], mode="goal")
    upstream(env, env.index["R4"])
    assert env._need_graph is not None


# --- the pair contract ----------------------------------------------------
def test_zero_goals_reproduces_the_old_single_target_behaviour(chain):
    t = make_task(chain, "R4", "heldout", seed=0)
    assert isinstance(t, Task)
    assert t.eval_goals == [0] and t.curriculum_goals == []
    assert all(g == 0 for _, g in t.train + t.test)
    assert sorted({s for s, _ in t.train}) + sorted({s for s, _ in t.test}) != []
    assert set(t.train).isdisjoint(t.test)


def test_goals_are_spread_over_the_depth_tiers(chain):
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=3)
    assert len(t.eval_goals) == 4                                 # the target plus three
    assert t.depth[0] == 4
    assert all(t.depth[g] is not None for g in t.eval_goals)
    assert {t.env.targets[g] for g in t.eval_goals} == set(t.env.targets[:4])   # no duplicates


def test_pairs_cover_every_scenario_and_goal(chain):
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=2)
    scen = sorted({s for s, _ in t.test})
    assert t.test == [(s, g) for s in scen for g in t.eval_goals]
    assert len(t.test) == len(scen) * 3


def test_goals_per_scenario_subsamples(chain):
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=3, goals_per_scenario=2)
    per = {}
    for s, g in t.test:
        per.setdefault(s, set()).add(g)
    assert per and all(len(v) == 2 for v in per.values())


def test_curriculum_goals_train_but_are_never_evaluated(chain):
    t = make_task(chain, "R4", "heldout", seed=0, goals=True)
    assert t.curriculum_goals                                      # R1..R3 are upstream of R4
    assert t.eval_goals == [0]
    assert {g for _, g in t.test} == {0}
    assert {g for _, g in t.train} == {0, *t.curriculum_goals}


def test_groups_are_expanded_to_pairs(chain):
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=2)
    assert t.groups and all(isinstance(p, tuple) and len(p) == 2 for ps in t.groups.values() for p in ps)
    assert set().union(*t.groups.values()) <= set(t.test)


def test_tiers(chain):
    assert tier_of(1) == "shallow" and tier_of(5) == "mid" and tier_of(12) == "deep"
    assert tier_of(None) == "unreachable"


def test_as_pairs_accepts_bare_scenarios():
    assert as_pairs([0, 2]) == [(0, 0), (2, 0)]
    assert as_pairs([(1, 3)]) == [(1, 3)]


# --- evaluation -----------------------------------------------------------
class _Oracle:
    """Walks towards the goal, else STOPs. Note the contract ``greedy_rollout``
    uses: the model is handed ``env.target``, the goal's **reaction** index, not
    its position in ``env.targets`` -- that is what marks the node for the GNN."""

    def __init__(self, env):
        self.env = env

    def __call__(self, si, ti, fired, **kw):
        import torch

        from rl.q_learning import need_graph
        e, s, goal = self.env, int(si[0]), int(ti[0])
        out = torch.full((1, e.n_actions), -1e9)
        if fires_to(e, s, goal) is None:
            out[0, e.STOP] = 1.0
            return out, torch.zeros(1)
        useful = {goal} | nx.ancestors(need_graph(e), goal)
        opts = sorted(e.enabled() & useful)
        out[0, goal if goal in opts else (opts[0] if opts else e.STOP)] = 1.0
        return out, torch.zeros(1)


def test_the_model_is_given_the_goals_reaction_index(chain):
    """Pins the contract _Oracle documents."""
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=2)
    seen = []

    class Spy(_Oracle):
        def __call__(self, si, ti, fired, **kw):
            seen.append(int(ti[0]))
            return super().__call__(si, ti, fired, **kw)

    evaluate(t.env, Spy(t.env), [(0, g) for g in t.eval_goals], t.names, task=t)
    assert set(seen) == {t.env.targets[g] for g in t.eval_goals}
    assert set(seen) != set(t.eval_goals)                 # goal index != reaction index here


def test_evaluate_reports_stop_base_rate_and_tiers(chain):
    t = make_task(chain, "R4", "heldout", seed=0, n_goals=2)
    env = t.env

    r = evaluate(env, _Oracle(env), t.test, t.names, task=t)
    assert 0.0 <= r["stop_rate"] <= 1.0
    assert set(r["by_tier"]) <= {"shallow", "mid", "deep"}
    assert sum(v["n"] for v in r["by_tier"].values()) == len(t.test)
    assert all(row["goal"] and row["tier"] for row in r["rows"])
