"""Per cascade and end target: fraction of HPA cell lines in which the
target is reachable (CellContext + propagate)."""
import pickle, os, time, collections
import pandas as pd
from reactome_graphs.context import CellContext, Expression, hpa_table
from reactome_graphs.propagate import scenario, FIRES
from rl.env import CascadeEnv
small = "data/hpa/rna_celline_cascade_genes.tsv"
cs = pickle.load(open("data/cascades/cascades.pkl", "rb"))
if not os.path.exists(small):
    genes = {d["gene"] for C in cs for _, d in C.nodes(data=True) if d.get("gene")}
    t = time.time()
    df = pd.read_csv("data/hpa/rna_celline.tsv.zip", sep="\t", usecols=["Gene name", "Cell line", "nTPM"])
    df[df["Gene name"].isin(genes)].to_csv(small, sep="\t", index=False)
    print("wrote", small, time.time() - t, flush=True)
expr = hpa_table(small)
lines = expr.contexts
print("cell lines", len(lines), flush=True)
import csv
keep = {r["id"] for r in csv.DictReader(open("data/cascades/cascades.csv")) if 15 <= int(r["reactions"]) <= 80
        and any(k in r["name"].lower() for k in ("signal", "cascade", "apoptosis", "activation", "receptor"))}
rows = []
t0 = time.time()
for C in cs:
    if C.graph["id"] not in keep:
        continue
    G = C.copy()
    CellContext(expr).apply(G)
    env = CascadeEnv(G)
    st = {ctx: scenario(G, context=ctx)["status"] for ctx in lines}
    for t in env.targets:
        r = env.reactions[t]
        frac = sum(st[c][r] == FIRES for c in lines) / len(lines)
        rows.append((C.graph["id"], C.graph["name"], env.n, env.name(t), frac))
    best = max((x for x in rows if x[0] == C.graph["id"]), key=lambda x: -abs(x[4] - 0.5))
    print(*best[:3], best[3][:60], round(best[4], 3), "t", round(time.time() - t0), flush=True)
pickle.dump(rows, open("results/rl_gnn/cell_survey.pkl", "wb"))
