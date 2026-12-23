"""Base rates per test group: always-STOP correctness, and for detached
unwired node groups the best constant link guess (one node for every test case)."""
import json, glob, collections, torch
from rl.tasks import load_cascade, make_task
from rl.q_learning import min_fires
from rl.graph_obs import GraphObs
from reactome_graphs.context import hpa_table
runs = {}
for f in sorted(glob.glob("results/rl_gnn/tasks/dqn_*_s0.json")):
    a = json.load(open(f))["config"]
    key = (a["task"], a["cascade"], a["target"])
    runs.setdefault(key, a)
expr, dump = None, {}
for (task, cid, target), a in runs.items():
    C = load_cascade(a["cascades"], cid)
    if task == "cellline":
        expr = expr or hpa_table(a["hpa"])
    task_ = make_task(C, target, task, seed=0, expression=expr)
    env, names, tr, te = task_.env, task_.names, task_.train, task_.test
    go = GraphObs(env)
    out, rec = [], {"stop": {}, "link_const": {}, "n": {}}
    for g, ix in task_.groups.items():
        if g.endswith("train"):
            continue
        stop = sum(min_fires(env, si, ti) is None for si, ti in ix) / len(ix)
        rec["stop"][g] = stop; rec["n"][g] = len(ix)
        s = f"{g} stop={stop:.2f}"
        out.append(s)
    for g, nodes in getattr(env, "unwired_groups", {}).items():
        nb = [set(go.links[go.idx[d]]) for d in nodes if d in go.idx]
        cnt = collections.Counter(x for n in nb for x in n)
        if cnt:
            best, _ = cnt.most_common(1)[0]
            rec["link_const"][g] = sum(best in n for n in nb) / len(nb)
            rec["n"][f"link_{g}"] = len(nb)
            out.append(f"link_{g} n={len(nb)} const={rec['link_const'][g]:.2f}")
    print(task, cid, " | ".join(out), flush=True)
    dump[f"{task}|{cid}"] = rec

with open("results/baselines.json", "w") as f:
    json.dump(dump, f, indent=1)
print("-> results/baselines.json")
