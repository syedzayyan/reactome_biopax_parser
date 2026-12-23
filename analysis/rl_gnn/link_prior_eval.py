"""Offline check of the pretrained link predictors (rl/link_prior.py) on the
newgene / drug task splits: top-1 link accuracy per unwired group vs the
best constant guess."""
import collections, sys, time, torch
from rl.tasks import load_cascade, make_task
from rl.graph_obs import GraphObs
from rl.link_prior import DrugKNN, train_gene_linker, train_drug_linker, prior_matrix, top1, _acc
from reactome_graphs.drugs import fingerprints

esm = torch.load("data/uniprot/esm2_35m.pt")
JOBS = {"newgene": [("R-HSA-202403", "Released NF-kB complex")],
        "drug": [("R-HSA-177929", "SOS1-mediated nucleotide exchange of RAS (EGF:EGFR"),
                 ("R-HSA-1227986:0", "RAS guanyl-nucleotide exchange mediated by SOS1 in complex with GRB2 a"),
                 ("R-HSA-74752", "GRB2:SOS1:p-Y-IRS1,p-Y-IRS2 mediated nucleotide exchange of RAS")]}
flags = {a for a in sys.argv[1:] if a.startswith("-")}
which = [a for a in sys.argv[1:] if not a.startswith("-")] or list(JOBS)

def const(go, nodes):
    nb = [set(go.links[go.idx[x]]) for x in nodes if x in go.idx]
    c = collections.Counter(y for n in nb for y in n)
    return max(sum(b in n for n in nb) for b in c) / len(nb) if c else float("nan")

for task in which:
    for cid, target in JOBS[task]:
        for seed in (0, 1):
            C = load_cascade("data/cascades/cascades.pkl", cid)
            env = make_task(C, target, task, seed=seed).env
            go = GraphObs(env)
            t0 = time.time()
            ug = env.unwired_groups
            if task == "newgene":
                ex = {_acc(env.C.nodes[x]) for x in ug["test"]} - {""}
                m = train_gene_linker("data/cascades/cascades.pkl", esm, ex, epochs=16, seed=seed, log=lambda s: None)
                P = prior_matrix(go, esm, gene=m)
            else:
                ex = set(ug["test_new"]) | set(ug["test_new_seen"])
                fp = fingerprints(list(env.drugs.values()))
                m = DrugKNN(ex, chembl="data/chembl/activities.csv" if "--chembl" in flags else None,
                            exclude_smiles=[env.drugs[x]["smiles"] for x in ex if x in env.drugs],
                            log=print if "-v" in flags else None) if "--knn" in flags else train_drug_linker(esm, ex, seed=seed, log=lambda s: None)
                P = prior_matrix(go, esm, drug=m, drug_fp=fp)
            row = " | ".join(f"{g} n={len(v)} prior={top1(go, P, v):.2f} const={const(go, v):.2f}" for g, v in ug.items())
            print(f"{task} {cid} s{seed} ({time.time() - t0:.0f}s): {row}", flush=True)
