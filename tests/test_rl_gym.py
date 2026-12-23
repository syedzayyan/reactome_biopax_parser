"""
The Gymnasium wrapper (rl/gym_env.py): API compliance, and that it changes
nothing about the dynamics or the information the agent is given.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_rl_gym.py -q
"""

import networkx as nx
import numpy as np
import pytest

from rl.env import CascadeEnv

gymnasium = pytest.importorskip("gymnasium", reason="rl.gym_env needs the 'gym' extra")

from rl.gym_env import ENV_ID, CascadeGym, register  # noqa: E402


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
    """A -(K)-> pA -> ppA, so R1 must fire before R2."""
    G = nx.MultiDiGraph()
    for n, g in [("A", "GA"), ("K", "GK")]:
        _protein(G, n, g)
    _protein(G, "pA", "GA", modifications=["p"])
    _protein(G, "ppA", "GA", modifications=["p", "p"])
    _reaction(G, "R1", 0, ["A"], ["pA"], catalyst="K")
    _reaction(G, "R2", 1, ["pA"], ["ppA"])
    G.add_edge("R1", "R2", key="next_step", flow="direct")      # flow= is what step_graph keeps
    return G


@pytest.fixture
def env(chain):
    return CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R2"], mode="goal", seed=0)


def test_spaces_match_the_env(env):
    g = CascadeGym(env)
    assert isinstance(g, gymnasium.Env)
    assert g.action_space.n == env.n_actions == env.n + 1
    assert g.observation_space["fired"].n == env.n
    assert g.observation_space["scenario"].n == len(env.scenarios)


def test_reset_and_step_signatures(env):
    g = CascadeGym(env)
    obs, info = g.reset(seed=0, options={"scenario": 0, "target": 0})
    assert g.observation_space.contains(obs)
    assert info == {}
    out = g.step(env.index["R1"])
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert g.observation_space.contains(obs)
    assert isinstance(reward, float) and isinstance(terminated, bool) and isinstance(truncated, bool)
    assert info["outcome"] == "fire"


def test_passes_the_gymnasium_env_checker(env):
    from gymnasium.utils.env_checker import check_env
    check_env(CascadeGym(env), skip_render_check=True)


def test_rewards_and_outcomes_are_unchanged(env):
    g = CascadeGym(env)
    g.reset(options={"scenario": 0, "target": 0})
    r1, r2 = env.index["R1"], env.index["R2"]

    _, reward, term, _, info = g.step(r2)                     # not enabled yet
    assert (info["outcome"], reward, term) == ("invalid", env.rewards["invalid"], False)
    _, reward, _, _, info = g.step(r1)
    assert (info["outcome"], reward) == ("fire", env.rewards["fire"])
    _, reward, _, _, info = g.step(r1)                        # already fired
    assert (info["outcome"], reward) == ("repeat", env.rewards["repeat"])
    _, reward, term, _, info = g.step(r2)                     # the target
    assert info["outcome"] == "goal" and term
    assert reward == env.rewards["fire"] + env.rewards["goal"]


def test_stop_is_right_only_when_the_goal_is_unreachable(env):
    g = CascadeGym(env)
    g.reset(options={"scenario": 1, "target": 0})              # catalyst knocked out
    _, reward, term, _, info = g.step(env.STOP)
    assert (info["outcome"], term) == ("stop_right", True)
    assert reward == env.rewards["stop_right"]

    g.reset(options={"scenario": 0, "target": 0})
    _, reward, term, _, info = g.step(env.STOP)
    assert (info["outcome"], reward) == ("stop_wrong", env.rewards["stop_wrong"])


def test_enabled_is_hidden_unless_asked_for(env):
    """The default must not leak which actions are legal: penalising invalid
    choices instead of masking them is the point of the task (rl/env.py)."""
    plain = CascadeGym(env)
    _, info = plain.reset(options={"scenario": 0, "target": 0})
    assert "action_mask" not in info and "reachable" not in info
    assert "action_mask" not in plain.step(env.index["R1"])[4]

    shown = CascadeGym(env, expose_enabled=True)
    _, info = shown.reset(options={"scenario": 0, "target": 0})
    mask = info["action_mask"]
    assert mask[env.index["R1"]] == 1 and mask[env.index["R2"]] == 0 and mask[env.STOP] == 1
    assert info["reachable"] is True


def test_observation_tracks_the_fired_set(env):
    g = CascadeGym(env)
    obs, _ = g.reset(options={"scenario": 0, "target": 0})
    assert obs["fired"].dtype == np.int8 and not obs["fired"].any()
    obs, *_ = g.step(env.index["R1"])
    assert obs["fired"][env.index["R1"]] == 1 and obs["fired"].sum() == 1


def test_seeded_resets_repeat(chain):
    def run(seed):
        e = CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R2"], mode="goal")
        g = CascadeGym(e)
        return [g.reset(seed=seed)[0]["scenario"] for _ in range(12)]
    assert run(3) == run(3)


def test_make_through_the_registry(chain):
    register()
    g = gymnasium.make(ENV_ID, cascade=chain, scenarios=[{}], targets=["R2"])
    obs, info = g.reset(seed=0)
    assert g.action_space.n == 3
    assert obs["fired"].sum() == 0
    g.close()
