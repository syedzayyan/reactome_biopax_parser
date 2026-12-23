"""
CascadeEnv (rl/env.py) and the tabular Q-learning sanity check.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_rl_env.py -q
"""

import networkx as nx
import pytest

from rl.env import CascadeEnv
from rl.q_learning import min_fires, optimal_return, rollout, train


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
    """R1: A -> pA (by K);  R2: pA -> ppA;  R3: ppA + B -> ppA:B;  plus a
    side branch R4: A -> A* that nothing needs."""
    G = nx.MultiDiGraph()
    for n, g in [("A", "GA"), ("K", "GK"), ("B", "GB")]:
        _protein(G, n, g)
    _protein(G, "pA", "GA", modifications=["p"])
    _protein(G, "ppA", "GA", modifications=["p", "p"])
    _protein(G, "A*", "GA", modifications=["ub"])
    G.add_node("ppA:B", kind="entity", entity_type="complex", logic="AND", name="ppA:B", location="cytosol")
    G.add_edge("ppA", "ppA:B", key="component")
    G.add_edge("B", "ppA:B", key="component")
    _reaction(G, "R1", 0, ["A"], ["pA"], catalyst="K")
    _reaction(G, "R2", 1, ["pA"], ["ppA"])
    _reaction(G, "R3", 2, ["ppA", "B"], ["ppA:B"])
    _reaction(G, "R4", 0, ["A"], ["A*"])
    G.add_edge("R1", "R2", key="next_step", flow="direct")
    G.add_edge("R2", "R3", key="next_step", flow="direct")
    return G


def test_enabling_follows_flow(chain):
    env = CascadeEnv(chain, targets=["R3"], mode="dense")
    i = env.index
    assert env.enabled() == {i["R1"], i["R4"]}
    _, r, *_ , info = env.step(i["R3"])
    assert info["outcome"] == "invalid" and r == -10 and not env.fired      # premature: state unchanged
    _, r, *_ = env.step(i["R1"])
    assert r == 10 and env.enabled() == {i["R2"], i["R4"]}
    _, r, *_ = env.step(i["R1"])
    assert r == 0                                                          # repeat: nothing happens


def test_dense_ends_when_nothing_left(chain):
    env = CascadeEnv(chain, mode="dense")
    i, total = env.index, 0
    for name in ["R1", "R4", "R2", "R3"]:
        _, r, term, *_ = env.step(i[name])
        total += r
    assert term and total == 40


def test_goal_and_knockout(chain):
    env = CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R3"], mode="goal")
    assert min_fires(env, 0) == 3                       # R4 is a detour
    assert optimal_return(env, 0) == 97 and optimal_return(env, 1) == 10
    env.reset(scenario=1)
    assert not env.reachable()
    _, r, term, *_ = env.step(env.index["R1"])
    assert r == -10 and not term                        # K knocked out: R1 can't fire
    _, r, term, *_ = env.step(env.STOP)
    assert r == 10 and term


def test_loop_members_enable_each_other():
    G = nx.MultiDiGraph()
    _protein(G, "X", "GX")
    _protein(G, "pX", "GX", modifications=["p"])
    _protein(G, "Y", "GY")
    _protein(G, "pY", "GY", modifications=["p"])
    _reaction(G, "L1", 0, ["X", "pY"], ["pX"])
    _reaction(G, "L2", 1, ["Y", "pX"], ["pY"])
    G.add_edge("L1", "L2", key="next_step", flow="direct")
    G.add_edge("L2", "L1", key="next_step", flow="direct")
    env = CascadeEnv(G, mode="dense")
    assert env.enabled()                                # a loop runs once entered


def test_q_learning_reaches_optimum(chain):
    env = CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R3"], mode="goal", seed=0)
    Q = train(env, episodes=2000, alpha=1.0, eps_start=0.1, q_init=100.0)
    for s in (0, 1):
        assert rollout(env, Q, s)[0] == optimal_return(env, s)
