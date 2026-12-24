"""Training and evaluation over the splits, scored against the Phase-0 baselines.

Accuracy on its own is close to meaningless here: most perturbations change
almost nothing, so echoing the wild-type state already scores well (Phase 0
measures exactly how well). Every run therefore reports, on its own
evaluation set:

``accuracy``           over every (scenario, reaction) pair
``wt_accuracy``        the same for echoing the wild type -- the baseline
``changed_recall``     of pairs whose true state differs from the wild type,
                       the share predicted correctly. This is the number the
                       experiment is about: it is 0 for the baseline by
                       construction, so any value above 0 is propagation the
                       model has actually learned.
``changed_precision``  of pairs the model moves off the wild type, the share
                       it moves correctly -- guards against a model that
                       simply predicts change everywhere
``macro_f1``           over the four states, which keeps ``blocked`` and
                       ``cut`` visible despite being rare

broken down by scenario class and by step depth, because the pre-registered
prediction is that a fixed-depth network fails as a function of depth.

Splits (``--split``): ``cascade`` holds out whole pathways, ``gene`` holds
out perturbed genes within seen pathways, ``target`` holds out drug target
sets. Gain-of-function scenarios are always evaluation-only.

    PYTHONPATH=. uv run --no-sync python -m sim.train --data data/sim/smoke --epochs 3
    PYTHONPATH=. uv run --no-sync python -m sim.train --data data/sim/full \
        --mode recurrent --n-steps 8 --split cascade --out results/sim/rec8_cascade.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reactome_graphs import scenarios as sc
from reactome_graphs.features import PERTURB
from sim.dataset import RELATIONS, load_cascade
from sim.model import N_STATES, RGCN, n_parameters

OUT = "results/sim"


def load_all(data: str) -> list[dict]:
    paths = sorted(glob.glob(str(Path(data) / "*.npz")))
    if not paths:
        raise SystemExit(f"no .npz under {data} -- run sim.dataset first")
    return [load_cascade(p) for p in paths]


def split(cascades: list[dict], how: str = "cascade", test_frac: float = 0.25,
          seed: int = 0) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(train, test)`` as lists of ``(cascade index, scenario index)``.

    Gain-of-function is forced into the test side whatever the split, and a
    scenario that changes nothing is kept -- learning that a perturbation is
    inert is part of the task, and dropping those would inflate every metric.
    """
    rng = random.Random(seed)
    train: list[tuple[int, int]] = []
    test: list[tuple[int, int]] = []

    if how == "cascade":
        order = list(range(len(cascades)))
        rng.shuffle(order)
        held = set(order[: max(1, round(test_frac * len(order)))])
        for ci, d in enumerate(cascades):
            for si, m in enumerate(d["meta"]):
                (test if ci in held or m["kind"] in sc.EVAL_ONLY else train).append((ci, si))
        return train, test

    if how == "gene":
        genes = sorted({g for d in cascades for m in d["meta"] for g in m["genes"]})
        rng.shuffle(genes)
        held = set(genes[: max(1, round(test_frac * len(genes)))])
        for ci, d in enumerate(cascades):
            for si, m in enumerate(d["meta"]):
                hit = bool(held & set(m["genes"])) or m["kind"] in sc.EVAL_ONLY
                (test if hit else train).append((ci, si))
        return train, test

    if how == "target":
        sets = sorted({m["target_set"] for d in cascades for m in d["meta"] if m["target_set"]})
        rng.shuffle(sets)
        held = set(sets[: max(1, round(test_frac * len(sets)))])
        for ci, d in enumerate(cascades):
            for si, m in enumerate(d["meta"]):
                hit = m["target_set"] in held or m["kind"] in sc.EVAL_ONLY
                (test if hit else train).append((ci, si))
        return train, test

    raise ValueError(f"unknown split {how!r}")


def features(d: dict, idx: list[int]) -> torch.Tensor:
    """``[len(idx), N, F]`` -- the shared static block plus each scenario's perturbation."""
    static = torch.from_numpy(d["static"]).unsqueeze(0).expand(len(idx), -1, -1)
    pert = torch.from_numpy(d["perturb"][idx])
    return torch.cat([static, pert], dim=-1)


def _batches(pairs: list[tuple[int, int]], batch: int, shuffle: bool, rng: random.Random):
    """Group by cascade -- one graph per forward pass, scenarios as the batch."""
    by: dict[int, list[int]] = collections.defaultdict(list)
    for ci, si in pairs:
        by[ci].append(si)
    keys = list(by)
    if shuffle:
        rng.shuffle(keys)
    for ci in keys:
        sis = by[ci]
        if shuffle:
            rng.shuffle(sis)
        for i in range(0, len(sis), batch):
            yield ci, sis[i: i + batch]


class Metrics:
    """Accumulates the counts every reported number is derived from."""

    def __init__(self) -> None:
        self.n = self.correct = 0
        self.changed = self.changed_hit = 0
        self.moved = self.moved_hit = 0
        self.conf = np.zeros((N_STATES, N_STATES), dtype=np.int64)
        self.wt_correct = 0
        self.by_kind: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
        self.by_depth: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])

    def add(self, pred: np.ndarray, true: np.ndarray, wt: np.ndarray,
            kinds: list[str], steps: np.ndarray) -> None:
        ok = pred == true
        ch = true != wt
        mv = pred != wt
        self.n += true.size
        self.correct += int(ok.sum())
        self.wt_correct += int((wt == true).sum())
        self.changed += int(ch.sum())
        self.changed_hit += int((ok & ch).sum())
        self.moved += int(mv.sum())
        self.moved_hit += int((ok & mv).sum())
        for t, p in zip(true.ravel(), pred.ravel()):
            self.conf[t, p] += 1
        for i, k in enumerate(kinds):
            a = self.by_kind[k]
            a[0] += true.shape[1]; a[1] += int(ok[i].sum())
            a[2] += int(ch[i].sum()); a[3] += int((ok[i] & ch[i]).sum())
        for j, s in enumerate(steps):
            a = self.by_depth[int(s)]
            a[0] += true.shape[0]; a[1] += int(ok[:, j].sum())
            a[2] += int(ch[:, j].sum()); a[3] += int((ok[:, j] & ch[:, j]).sum())

    def macro_f1(self) -> float:
        fs = []
        for c in range(N_STATES):
            tp = self.conf[c, c]
            fp = self.conf[:, c].sum() - tp
            fn = self.conf[c, :].sum() - tp
            if tp + fn == 0:
                continue
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn)
            fs.append(2 * p * r / (p + r) if p + r else 0.0)
        return float(np.mean(fs)) if fs else 0.0

    def summary(self) -> dict:
        def frac(a, b):
            return a / b if b else 0.0
        return {
            "pairs": self.n,
            "accuracy": frac(self.correct, self.n),
            "wt_accuracy": frac(self.wt_correct, self.n),
            "changed_pairs": self.changed,
            "changed_recall": frac(self.changed_hit, self.changed),
            "changed_precision": frac(self.moved_hit, self.moved),
            "macro_f1": self.macro_f1(),
            "by_kind": {k: {"pairs": v[0], "accuracy": frac(v[1], v[0]),
                            "changed": v[2], "changed_recall": frac(v[3], v[2])}
                        for k, v in sorted(self.by_kind.items())},
            "by_depth": {str(k): {"pairs": v[0], "accuracy": frac(v[1], v[0]),
                                  "changed": v[2], "changed_recall": frac(v[3], v[2])}
                         for k, v in sorted(self.by_depth.items())},
        }


@torch.no_grad()
def evaluate(model: RGCN, cascades: list[dict], pairs: list[tuple[int, int]],
             batch: int, device: str) -> dict:
    model.eval()
    m = Metrics()
    for ci, sis in _batches(pairs, batch, False, random.Random(0)):
        d = cascades[ci]
        x = features(d, sis).to(device)
        ei = torch.from_numpy(d["edge_index"]).to(device)
        er = torch.from_numpy(d["edge_rel"]).to(device)
        logits = model(x, ei, er, d["n_reactions"])
        pred = logits.argmax(-1).cpu().numpy()
        true = d["labels"][sis].astype(np.int64)
        wt = np.broadcast_to(d["wt"].astype(np.int64), true.shape)
        m.add(pred, true, wt, [d["meta"][s]["kind"] for s in sis], d["steps"])
    return m.summary()


def train(model: RGCN, cascades: list[dict], tr: list[tuple[int, int]], te: list[tuple[int, int]],
          epochs: int, lr: float, batch: int, device: str, weight_changed: float,
          seed: int, checkpoint: str | Path | None = None,
          meta: dict | None = None) -> dict:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    hist: list[dict] = []
    ev: dict = {}
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        t0 = time.perf_counter()
        for ci, sis in _batches(tr, batch, True, rng):
            d = cascades[ci]
            x = features(d, sis).to(device)
            ei = torch.from_numpy(d["edge_index"]).to(device)
            er = torch.from_numpy(d["edge_rel"]).to(device)
            y = torch.from_numpy(d["labels"][sis].astype(np.int64)).to(device)
            wt = torch.from_numpy(d["wt"].astype(np.int64)).to(device).expand_as(y)
            logits = model(x, ei, er, d["n_reactions"])
            loss = F.cross_entropy(logits.reshape(-1, N_STATES), y.reshape(-1), reduction="none")
            # the pairs that differ from the wild type are the rare, informative
            # ones; without an upweight the majority class dominates the gradient
            # and the model converges on echoing the wild type.
            w = torch.where(y != wt, weight_changed, 1.0).reshape(-1)
            loss = (loss * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * y.numel(); n += y.numel()
        ev = evaluate(model, cascades, te, batch, device)
        hist.append({"epoch": ep, "loss": tot / max(n, 1), **{k: ev[k] for k in
                     ("accuracy", "wt_accuracy", "changed_recall", "changed_precision", "macro_f1")}})
        # Checkpoint every epoch. The deep configurations run for many hours, and
        # a walltime kill used to lose the whole run -- two tasks in the first
        # batch died at epoch 30/30, with the result computed but never written.
        # Writing as we go means a kill costs the train-set evaluation and
        # nothing else. Written to a temporary name and renamed so a kill during
        # the write cannot leave a half-parsed file behind.
        if checkpoint:
            tmp = Path(f"{checkpoint}.partial")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(
                {"history": hist, "test": ev, "train": None, "complete": False,
                 "config": meta or {}}, indent=2))
            tmp.replace(checkpoint)
        print(f"  epoch {ep:3d}  loss {tot / max(n, 1):.4f}  "
              f"acc {ev['accuracy']:.4f} (wt {ev['wt_accuracy']:.4f})  "
              f"changed recall {ev['changed_recall']:.4f}  prec {ev['changed_precision']:.4f}  "
              f"macroF1 {ev['macro_f1']:.4f}  {time.perf_counter() - t0:.1f}s", flush=True)
    # `ev` is the last epoch's test evaluation. evaluate() is deterministic --
    # model.eval(), no shuffling, a fixed RNG -- and the weights have not changed
    # since, so recomputing it here would give exactly the same numbers for
    # another full pass over the test set. Reuse it.
    return {"history": hist, "test": ev, "complete": True,
            "train": evaluate(model, cascades, tr, batch, device)}


def summarise(folder: str) -> list[dict]:
    """The 63-run grid as one table: depth against changed-recall, per split.

    Accuracy is printed beside the echo-wild-type baseline for the same
    evaluation set, since the two are only comparable that way.
    """
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        c, t = r["config"], r["test"]
        rows.append({"run": path.stem, "mode": c["mode"], "depth": c["depth"],
                     "split": c["split"], "seed": c["seed"], "params": c["params"],
                     "accuracy": t["accuracy"], "wt_accuracy": t["wt_accuracy"],
                     "changed_recall": t["changed_recall"],
                     "changed_precision": t["changed_precision"],
                     "macro_f1": t["macro_f1"],
                     # Runs cancelled at the walltime are checkpointed each epoch,
                     # so their numbers are real but come from fewer epochs than
                     # asked for. Pooling them with finished runs unflagged would
                     # understate the finished ones.
                     "complete": r.get("complete", True),
                     "epochs_done": len(r.get("history", []))})
    if not rows:
        raise SystemExit(f"no *.json under {folder}")
    key = collections.defaultdict(list)
    for r in rows:
        key[(r["split"], r["mode"], r["depth"])].append(r)
    part = [r for r in rows if not r["complete"]]
    print(f"\n{len(rows)} runs from {folder}"
          + (f"  ({len(part)} incomplete, marked *)" if part else "") + "\n")
    print(f"  {'split':9s} {'mode':10s} {'depth':>5s} {'seeds':>5s} {'params':>9s} "
          f"{'accuracy':>9s} {'echo-wt':>9s} {'chg recall':>11s} {'chg prec':>9s} {'macroF1':>8s}")
    for (sp, mo, de), rs in sorted(key.items()):
        # noqa: the marker is computed per group below
        def m(f):
            return float(np.mean([r[f] for r in rs]))
        mark = "*" if any(not r["complete"] for r in rs) else " "
        print(f"  {sp:9s} {mo:10s} {de:5d} {len(rs):4d}{mark} {rs[0]['params']:9,d} "
              f"{m('accuracy'):9.4f} {m('wt_accuracy'):9.4f} {m('changed_recall'):11.4f} "
              f"{m('changed_precision'):9.4f} {m('macro_f1'):8.4f}")
    return rows


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summarise", default=None, metavar="DIR",
                   help="tabulate an array job's *.json instead of training")
    p.add_argument("--data", default="data/sim/full")
    p.add_argument("--split", default="cascade", choices=list(("cascade", "gene", "target")))
    p.add_argument("--mode", default="fixed", choices=["fixed", "recurrent"])
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=8)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--weight-changed", type=float, default=5.0)
    p.add_argument("--test-frac", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    if a.summarise:
        return {"runs": summarise(a.summarise)}

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cascades = load_all(a.data)
    if a.limit:
        cascades = cascades[: a.limit]
    tr, te = split(cascades, a.split, a.test_frac, a.seed)
    in_dim = cascades[0]["static"].shape[1] + len(PERTURB)
    model = RGCN(in_dim, len(RELATIONS), hidden=a.hidden, n_layers=a.n_layers,
                 n_steps=a.n_steps, mode=a.mode, dropout=a.dropout).to(a.device)

    print(f"{len(cascades)} cascades  train {len(tr):,} / test {len(te):,} pairs  "
          f"split={a.split}  mode={a.mode} depth={model.depth} "
          f"params={n_parameters(model):,}")
    cfg = vars(a) | {"depth": model.depth, "params": n_parameters(model),
                     "n_cascades": len(cascades),
                     "n_train": len(tr), "n_test": len(te)}
    res = train(model, cascades, tr, te, a.epochs, a.lr, a.batch, a.device,
                a.weight_changed, a.seed, checkpoint=a.out, meta=cfg)
    res["config"] = cfg

    t = res["test"]
    print(f"\nTEST  accuracy {t['accuracy']:.4f}   echo-wild-type {t['wt_accuracy']:.4f}")
    print(f"      changed pairs {t['changed_pairs']:,}  recall {t['changed_recall']:.4f}  "
          f"precision {t['changed_precision']:.4f}  macro-F1 {t['macro_f1']:.4f}")
    if t["by_kind"]:
        print(f"\n  {'class':10s} {'pairs':>9s} {'accuracy':>9s} {'changed':>9s} {'recall':>8s}")
        for k, v in t["by_kind"].items():
            print(f"  {k:10s} {v['pairs']:9,d} {v['accuracy']:9.4f} {v['changed']:9,d} "
                  f"{v['changed_recall']:8.4f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"\nwrote {a.out}")
    return res


if __name__ == "__main__":
    main()
