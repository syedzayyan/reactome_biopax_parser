"""
GNN agents (rl/graph_obs.py, rl/gnn.py, rl/dqn.py, rl/ppo.py) on the toy
chain from test_rl_env.py.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_rl_gnn.py -q
"""

import torch

from rl.dqn import train as train_dqn
from rl.env import CascadeEnv
from rl.gnn import GraphHeads
from rl.graph_obs import DYN, GraphObs
from rl.ppo import train as train_ppo
from rl.tasks import evaluate

from test_rl_env import chain  # noqa: F401  (fixture)


def _env(G):
    return CascadeEnv(G, scenarios=[{}, {"genes": ["GK"]}], targets=["R3"], mode="goal", seed=0)


def test_features_give_leaf_knockout_and_made_not_enabled(chain):
    env = _env(chain)
    go = GraphObs(env)
    i = env.index
    fired = torch.zeros(2, env.n)
    fired[1, i["R1"]] = 1.0
    X = go.features(torch.tensor([0, 1]), torch.tensor([i["R3"]] * 2), fired)
    dyn = {k: go.n_static + j for j, k in enumerate(DYN)}
    assert X.shape == (2, go.N, go.n_features)
    assert X[1, go.idx["pA"], dyn["made"]] == 1 and X[0, go.idx["pA"], dyn["made"]] == 0
    assert X[1, go.idx["K"], dyn["absent"]] == 1                   # the knocked-out protein itself
    assert X[0, go.idx["K"], dyn["absent"]] == 0
    assert X[:, go.idx["R3"], dyn["target"]].tolist() == [1, 1]
    assert X[1, i["R1"], dyn["fired"]] == 1


def test_towers_keep_views_independent(chain):
    """Before the joint layers, an event embedding can't depend on entity features."""
    env = _env(chain)
    go = GraphObs(env)
    net = GraphHeads(go, d=8, arch="towers")
    X = go.features(torch.tensor([0]), torch.tensor([env.index["R3"]]), torch.zeros(1, env.n))
    X2 = X.clone()
    X2[0, go.n_react:, :] += 1.0                                     # perturb every entity
    _, T1 = net.enc(X)
    _, T2 = net.enc(X2)
    assert torch.allclose(T1[0, :go.n_react], T2[0, :go.n_react])
    assert not torch.allclose(T1[0, go.n_react:], T2[0, go.n_react:])


def test_alignment_loss_trains(chain):
    env = _env(chain)
    go = GraphObs(env)
    torch.manual_seed(0)
    net = GraphHeads(go, d=16, arch="towers")
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    args = torch.tensor([0]), torch.tensor([env.index["R3"]]), torch.zeros(1, env.n)
    first = None
    for _ in range(100):
        _, _, T = net(*args, return_towers=True)
        loss = net.alignment_loss(T)
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first


def test_dqn_and_ppo_solve_chain(chain):
    env = _env(chain)
    q, _ = train_dqn(env, [0, 1], steps=1500, n_envs=4, d=16, seed=0, log=lambda *_: None)
    assert evaluate(env, q, [0, 1])["optimal_rate"] == 1.0
    # on-policy PPO needs the goal curriculum (shallow targets first), else it collapses to STOP
    genv = CascadeEnv(chain, scenarios=[{}, {"genes": ["GK"]}], targets=["R3", "R1", "R2", "R4"], mode="goal", seed=0)
    # training is over (scenario, goal) pairs now, so the curriculum lives in the pair list
    net, _ = train_ppo(genv, [(s, g) for s in (0, 1) for g in range(4)],
                       iters=150, n_envs=8, horizon=16, d=16, seed=0, log=lambda *_: None)
    assert evaluate(genv, net, [0, 1])["optimal_rate"] == 1.0


def test_unwired_node_leaves_no_trace(chain):
    """An unwired protein has no edges in any scenario, so (without soft
    links) knocking it out changes nothing but its own embedding: nothing
    on the graph says where it belongs. Soft links do let it through."""
    env = _env(chain)
    env.unwired = {"K"}
    env.unwired_train = set()
    go = GraphObs(env)
    k = go.idx["K"]
    src, dst, _, _ = go.edges_for(list(range(len(go._edges))))
    assert k not in set(src.tolist()) | set(dst.tolist())
    assert go.links[k]                                              # true links kept for evaluation
    torch.manual_seed(0)
    args = (torch.tensor([0, 1]), torch.tensor([env.index["R3"]] * 2), torch.zeros(2, env.n))
    H, _ = GraphHeads(go, d=8).enc(go.features(*args), args[0])
    others = [i for i in range(go.N) if i != k]
    assert torch.allclose(H[0, others], H[1, others])
    net = GraphHeads(go, d=8, soft=True)
    o = net(*args, return_all=True)
    H2, _ = net.enc(go.features(*args), args[0])
    assert o["D"].tolist() == [[k], [k]]
    assert not torch.allclose(H2[0, others], H2[1, others])
    assert net.link_loss(o) is None                                  # a test node: never supervised
    env.unwired_train = {"K"}
    go2 = GraphObs(env)
    net2 = GraphHeads(go2, d=8, soft=True)
    assert net2.link_loss(net2(*args, return_all=True)) is not None
