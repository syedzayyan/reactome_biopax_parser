"""
Rerouting (rl/reroute.py): the labels every number on that task rests on.

``route_kind`` has to agree exactly with what the trivial rungs actually do,
because the whole point of the task is that both of them fail on the rerouted
pairs. The strongest check available is therefore behavioural: run
``AlwaysStop`` and ``WildTypePath`` and assert they are right on precisely the
labels that say they should be.

    PYTHONPATH=. python -m pytest tests/test_rl_reroute.py -q
"""

import networkx as nx
import pytest

from rl.baselines import AlwaysStop, Oracle, StopOrReplay, WildTypePath
from rl.env import CascadeEnv
from rl.q_learning import fires_to, shortest_fire_path
from rl.reroute import REROUTED, census, lesions_for_goal, probe, route_kind, route_valid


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
    """A -> R1 -> R2 -> R3 -> R4: one route, no redundancy, like the real
    cascades. Blocking R2 kills R3 and R4; forcing R3 brings them back by a
    route that starts at R3."""
    G = nx.MultiDiGraph()
    _protein(G, "A", "GA")
    for i in range(1, 5):
        _protein(G, f"A{i}", "GA", modifications=["p"] * i)
    _reaction(G, "R1", 0, ["A"], ["A1"])
    _reaction(G, "R2", 1, ["A1"], ["A2"])
    _reaction(G, "R3", 2, ["A2"], ["A3"])
    _reaction(G, "R4", 3, ["A3"], ["A4"])
    for a, b in [("R1", "R2"), ("R2", "R3"), ("R3", "R4")]:
        G.add_edge(a, b, key="next_step", flow="direct")
    return G


def _env(chain, specs):
    return CascadeEnv(chain, scenarios=[{}] + list(specs), targets=["R4"], mode="goal")


# --- the classifier -------------------------------------------------------
def test_wild_type_is_intact(chain):
    env = _env(chain, [])
    assert route_kind(env, 0, env.index["R4"]) == "intact"


def test_a_lesion_off_the_route_leaves_it_intact(chain):
    """R1..R3 are the route to R4; nothing else is, so blocking R4 itself is
    the only lesion that can touch it -- use a goal that has a sibling."""
    env = _env(chain, [{"blocked": ["R4"]}])
    assert route_kind(env, 1, env.index["R3"]) == "intact"       # R3 is upstream of the lesion
    assert route_kind(env, 1, env.index["R4"]) == "dead"


def test_a_lesion_on_the_route_kills_the_goal_without_redundancy(chain):
    env = _env(chain, [{"blocked": ["R2"]}])
    assert route_kind(env, 1, env.index["R4"]) == "dead"
    assert fires_to(env, 1, env.index["R4"]) is None


def test_forcing_below_the_lesion_is_a_bypass(chain):
    env = _env(chain, [{"blocked": ["R2"], "forced": ["R3"]}])
    g = env.index["R4"]
    assert route_kind(env, 1, g) == "bypass"
    assert fires_to(env, 1, g) == 2                              # R3 then R4, not 4 steps
    assert fires_to(env, 0, g) == 4


def test_route_valid_is_what_wild_type_path_experiences(chain):
    env = _env(chain, [{"blocked": ["R2"], "forced": ["R3"]}])
    path = shortest_fire_path(env, 0, env.index["R4"])
    assert route_valid(env, 0, path)
    assert not route_valid(env, 1, path)                         # R2 is gone


# --- the labels must match what the baselines actually do -----------------
@pytest.mark.parametrize("goal", ["R3", "R4"])
def test_each_label_predicts_the_trivial_rungs_exactly(chain, goal):
    specs = [{"blocked": ["R2"]}, {"blocked": ["R2"], "forced": ["R3"]},
             {"blocked": ["R4"]}, {"forced": ["R3"]}]
    env = _env(chain, specs)
    g = env.index[goal]
    stop, wt, soc, orc = AlwaysStop(env), WildTypePath(env), StopOrReplay(env), Oracle(env)
    for si in range(len(env.scenarios)):
        kind = route_kind(env, si, g)
        right = lambda p: _rollout_correct(env, p, si, g)
        assert right(stop) == (kind == "dead"), (goal, si, kind, "always_stop")
        assert right(wt) == (kind == "intact"), (goal, si, kind, "wild_type_path")
        # the no-search ceiling is right on everything but a changed route
        assert right(soc) == (kind in ("dead", "intact")), (goal, si, kind, "stop_or_wild_type")
        assert right(orc), (goal, si, kind, "oracle")
        if kind in REROUTED:
            assert not right(stop) and not right(wt)


def _rollout_correct(env, policy, si: int, goal: int) -> bool:
    """Greedy episode driven by ``policy``, ending the way ``evaluate`` scores:
    the goal fired, or STOP when it could not."""
    env.reset(scenario=si)
    env.target = goal
    fired, outcome = frozenset(), None
    for _ in range(env.max_steps):
        a = policy.act(si, goal, fired)
        if a == env.STOP:
            outcome = "stop_right" if goal not in env.scenarios[si].can_fire else "stop_wrong"
            break
        if a in env.enabled(fired, env.scenarios[si]):
            fired = fired | {a}
            if a == goal:
                outcome = "goal"
                break
    return outcome in ("goal", "stop_right")


# --- the generators -------------------------------------------------------
def test_probing_does_not_leave_scenarios_behind(chain):
    """A probe that forgets to pop shifts every later scenario index against
    whatever list the caller keeps beside env.scenarios -- silent, not an
    error, so it is pinned here."""
    env = _env(chain, [])
    before = len(env.scenarios)
    probe(env, {"blocked": ["R2"]}, env.index["R4"])
    lesions_for_goal(env, env.index["R4"])
    census(env, [env.index["R4"]])
    assert len(env.scenarios) == before


def test_lesions_for_goal_covers_the_route_and_rescues_it(chain):
    env = _env(chain, [])
    out = lesions_for_goal(env, env.index["R4"], rescues=3)
    sites = {les.site for les in out}
    assert sites == {env.index[r] for r in ("R1", "R2", "R3")}   # the route, never the goal
    rescues = {(les.site, les.rescue) for les in out if les.rescue is not None}
    assert rescues                                               # a tree is still rescuable
    for site, rescue in rescues:
        assert rescue != site
        assert fires_to(env, probe_index(env, site, rescue), env.index["R4"]) is not None


def probe_index(env, site: int, rescue: int) -> int:
    env.scenarios.append(env._make({"blocked": [env.reactions[site]], "forced": [env.reactions[rescue]]}))
    return len(env.scenarios) - 1


def test_census_counts_every_probe_once(chain):
    env = _env(chain, [])
    goals = [env.index["R4"]]
    c = census(env, goals)
    assert sum(c.values()) == len(lesions_for_goal(env, env.index["R4"], rescues=1))
    assert c["dead"] and c["bypass"]                              # a chain gives both


# --- the task -------------------------------------------------------------
@pytest.fixture
def long_chain():
    """Eight reactions in a line, so there are enough lesion sites to split."""
    G = nx.MultiDiGraph()
    _protein(G, "A", "GA")
    for i in range(1, 9):
        _protein(G, f"A{i}", "GA", modifications=["p"] * i)
    _reaction(G, "R1", 0, ["A"], ["A1"])
    for i in range(2, 9):
        _reaction(G, f"R{i}", i - 1, [f"A{i-1}"], [f"A{i}"])
    for i in range(1, 8):
        G.add_edge(f"R{i}", f"R{i+1}", key="next_step", flow="direct")
    return G


def test_test_lesion_sites_are_never_blocked_in_training(long_chain):
    """The generalisation claim of the task: a test pair's lesion is at a
    position the agent never saw blocked. If the split leaked, a score there
    could be memorised instead of routed."""
    from rl.tasks import make_task
    task = make_task(long_chain, "R8", "reroute", seed=0, n_goals=3)
    blocked = lambda si: frozenset(task.env.scenarios[si].spec.get("blocked", ()))
    train_sites = set().union(*(blocked(s) for s, _ in task.train)) if task.train else set()
    test_sites = set().union(*(blocked(s) for s, _ in task.test)) if task.test else set()
    assert test_sites and not (test_sites & train_sites)


def test_every_test_pair_is_labelled_and_balanced(long_chain):
    """Balancing equalises the labels that clear ``min_kind`` (default 10);
    a rarer one keeps what it has rather than crushing the rest down to it.
    On this toy graph ``intact`` is below the floor, which is the case that
    distinguishes the two halves of the rule."""
    from rl.tasks import make_task
    task = make_task(long_chain, "R8", "reroute", seed=0, n_goals=3)
    assert all(p in task.kind for p in task.train + task.test)
    counts = {k: sum(task.kind[p] == k for p in task.test) for k in ("dead", "intact", "bypass")}
    big = [v for v in counts.values() if v >= 10]
    assert len(big) >= 2 and max(big) == min(big), counts
    assert all(v < 10 for v in counts.values() if v not in big or v < 10), counts
