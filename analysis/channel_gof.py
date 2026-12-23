"""Are ion channels a non-cancer source of gain-of-function supervision?

The pooled mechanism sources (`results.mechanism_sources`) give GoF for only
293 cascade genes, and the directional ones are concentrated in oncogenes and
kinases, so a model trained on them extrapolates across a modality boundary
when applied to anything else. Ion channels are the obvious counterweight:
channelopathies are overwhelmingly dominant Mendelian disease, and the
literature direction is usually gain of function.

Three questions, each measured rather than assumed:

1. **Coverage** -- how many channel proteins are in the corpus at all, in how
   many cascades, and how large are those cascades.
2. **Label enrichment** -- whether channels really are GoF-enriched relative
   to the rest of the corpus, against the Badonyi proteome-scale predictions.
   Reported excluding that model's own training genes, since 20 of the
   channel genes are in it; and against the proteome base rate, because the
   GOF percentile is 25% in the top quartile by construction.
3. **Reaction-level usability** -- whether a channel GoF does anything the
   propagator can see. It does not, in the same way kinase GoF does not: the
   channel's reaction already fires in the wild type, so an agonist alone
   changes nothing and GoF is informative only as a rescue under a background
   knockout.

The channel set is UniProt keyword KW-0407 (Ion channel), reviewed human:

    curl -A reactome-graphs/0.1 --get https://rest.uniprot.org/uniprotkb/stream \
      --data-urlencode 'query=(keyword:KW-0407) AND (organism_id:9606) AND (reviewed:true)' \
      --data-urlencode 'fields=accession,gene_primary,protein_name,keyword,cc_subcellular_location' \
      --data-urlencode 'format=tsv' -o data/uniprot/human_ion_channels.tsv

    PYTHONPATH=. uv run --no-sync python -m analysis.channel_gof
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

import openpyxl

from reactome_graphs.propagate import FIRES, scenario
from analysis.mechanism_coverage import cascade_genes, g2p_labels, uniprot_labels
from analysis.mechanism_sources import badonyi_labels, intogen_labels

CHANNELS = "data/uniprot/human_ion_channels.tsv"
CASCADES = "data/cascades/cascades.pkl"
BADONYI_S3 = "data/badonyi/journal.pone.0307312.xlsx"
BADONYI_S1 = "data/badonyi/Supplementary_Data_1.xlsx"


def channel_genes(path: str = CHANNELS) -> dict[str, set[str]]:
    """``{gene: {UniProt keywords}}`` for reviewed human ion channels."""
    out: dict[str, set[str]] = {}
    with open(path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gene = row["Gene Names (primary)"].strip()
            if gene:
                out[gene] = {k.strip() for k in row["Keywords"].split(";")}
    return out


def badonyi_predictions(path: str = BADONYI_S3) -> dict[str, dict]:
    """Proteome-scale mechanism predictions, table_S3: 20,365 genes.

    ``train_dn_gof_lof`` flags membership of the model's own training set
    ("0|0|0" = held out); ``GOF_pctl`` is the percentile of the GOF
    probability against the proteome, so 0.25 is the top quartile.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["table_S3"].iter_rows(values_only=True)
    header = list(next(rows))
    out = {d["gene"]: d for d in (dict(zip(header, r)) for r in rows)}
    wb.close()
    return out


def badonyi_phenotypes(path: str = BADONYI_S1) -> list[dict]:
    """Per-(gene, OMIM phenotype) posteriors, Supplementary Data 1.

    The posteriors are documented as interpretable **only for dominant
    inheritance**; callers must filter on ``inheritance == "AD"`` or the
    sheet calls autosomal-recessive cystic fibrosis a gain of function.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["SupplementaryData1"].iter_rows(values_only=True)
    header = list(next(rows))
    out = [dict(zip(header, r)) for r in rows]
    wb.close()
    return out


def _genes(C) -> set[str]:
    return {d["gene"] for _, d in C.nodes(data=True)
            if d.get("entity_type") == "protein" and d.get("gene")}


def coverage(cascades, channels: dict) -> list[dict]:
    """Per cascade: channel genes present, and the cascade's size."""
    out = []
    for C in cascades:
        hit = sorted(_genes(C) & set(channels))
        if hit:
            out.append({"cascade": C.graph["name"], "cascade_id": C.graph["id"],
                        "reactions": int(C.graph["reactions"]),
                        "n_channels": len(hit), "channels": "|".join(hit)})
    return sorted(out, key=lambda r: -r["n_channels"])


def enrichment(corpus: set[str], channels: set[str], pred: dict,
               quantile: float = 0.25, drop_training: bool = True) -> dict:
    """Share of genes in the top ``quantile`` of GOF probability, channels
    against the rest of the corpus. Fisher exact if scipy is importable."""
    def keep(gs):
        return [g for g in gs if g in pred
                and (not drop_training or pred[g]["train_dn_gof_lof"] == "0|0|0")]

    ch, rest = keep(corpus & channels), keep(corpus - channels)
    top = lambda gs: sum(1 for g in gs if float(pred[g]["GOF_pctl"]) <= quantile)
    a, c = top(ch), top(rest)
    out = {"channel_n": len(ch), "channel_top": a, "other_n": len(rest), "other_top": c,
           "channel_rate": a / len(ch) if ch else None,
           "other_rate": c / len(rest) if rest else None, "p": None}
    try:
        from scipy.stats import fisher_exact
        out["p"] = fisher_exact([[a, len(ch) - a], [c, len(rest) - c]])[1]
    except ImportError:
        pass
    return out


def agonist_alone(cascades, channels: set[str]) -> tuple[int, int]:
    """``(pairs, pairs whose firing set differs from the wild type)`` for
    agonising each channel with nothing else perturbed. Expected to be
    (n, 0): the channel's reaction already fires, so forcing it is a no-op.
    """
    pairs = changed = 0
    for C in cascades:
        chans = sorted(_genes(C) & channels)
        if not chans:
            continue
        wt = {r for r, s in scenario(C)["status"].items() if s == FIRES}
        for channel in chans:
            pairs += 1
            got = {r for r, s in scenario(C, agonise=[channel])["status"].items() if s == FIRES}
            changed += got != wt
    return pairs, changed


def rescues(cascades, channels: set[str]) -> tuple[list[dict], int]:
    """Agonist rescues: for each channel gene, each single-gene knockout that
    costs the cascade something, does agonising the channel recover any of it.

    An agonist alone is vacuous (the channel's reaction already fires), so the
    rescue is the only informative scenario. Returns the rescues and the number
    of (channel, background) pairs tested.
    """
    out, tested = [], 0
    for C in cascades:
        genes = _genes(C)
        chans = sorted(genes & channels)
        if not chans:
            continue
        wt = {r for r, s in scenario(C)["status"].items() if s == FIRES}
        if not wt:
            continue
        breakers = {}
        for g in sorted(genes):
            fires = {r for r, s in scenario(C, genes=[g])["status"].items() if s == FIRES}
            if len(fires) < len(wt):
                breakers[g] = fires
        for channel in chans:
            for bg, broken in breakers.items():
                if bg == channel:
                    continue
                tested += 1
                got = {r for r, s in scenario(C, genes=[bg], agonise=[channel])["status"].items()
                       if s == FIRES}
                if len(got) > len(broken):
                    out.append({"cascade": C.graph["name"], "cascade_id": C.graph["id"],
                                "reactions": int(C.graph["reactions"]), "channel": channel,
                                "knockout": bg, "wt_fires": len(wt),
                                "ko_fires": len(broken), "rescued_fires": len(got)})
    return out, tested


def report() -> dict:
    channels = channel_genes()
    cascades = pickle.load(open(CASCADES, "rb"))
    per_cascade, _ = cascade_genes()
    corpus = set().union(*per_cascade.values())
    hit = corpus & set(channels)

    cov = coverage(cascades, channels)
    pred = badonyi_predictions()
    enr = enrichment(corpus, set(channels), pred)

    sources = {"G2P": g2p_labels(), "UniProt prose": uniprot_labels(),
               "IntOGen": intogen_labels()[0], "Badonyi (curated)": badonyi_labels()[0]}
    labels = {name: {"labelled": sum(1 for g in hit if g in d),
                     "GoF": sum(1 for g in hit if "GoF" in d.get(g, ())),
                     "LoF": sum(1 for g in hit if "LoF" in d.get(g, ()))}
              for name, d in sources.items()}
    curated_gof = sorted(g for g in hit if "GoF" in sources["Badonyi (curated)"].get(g, ()))

    ad = [d for d in badonyi_phenotypes() if d["gene"] in hit and d["inheritance"] == "AD"]
    pheno = {"rows": len(ad), "genes": len({d["gene"] for d in ad}),
             "postMAX": dict(collections.Counter(d["postMAX"] for d in ad))}

    alone_pairs, alone_changed = agonist_alone(cascades, set(channels))
    resc, tested = rescues(cascades, set(channels))

    print(f"channel genes: {len(channels)} human reviewed, {len(hit)} in the corpus, "
          f"{len(cov)} cascades, median {sorted(c['reactions'] for c in cov)[len(cov) // 2]} reactions")
    print("\nlabel coverage over the corpus channel genes:")
    for name, d in labels.items():
        print(f"  {name:20s} labelled {d['labelled']:3d}  GoF {d['GoF']:3d}  LoF {d['LoF']:3d}")
    print(f"  Badonyi curated GoF: {curated_gof}")
    print(f"\nBadonyi AD phenotypes: {pheno['rows']} rows over {pheno['genes']} genes, "
          f"postMAX {pheno['postMAX']}")
    print(f"\nGOF top-quartile enrichment (training genes excluded): "
          f"channels {enr['channel_top']}/{enr['channel_n']} = {enr['channel_rate']:.1%} vs "
          f"other {enr['other_top']}/{enr['other_n']} = {enr['other_rate']:.1%}, p = {enr['p']:.2e}")
    print(f"\nagonist alone: {alone_changed} of {alone_pairs} (cascade, channel) pairs "
          f"change the firing set")
    print(f"\nagonist rescues: {len(resc)} of {tested} (channel, knockout) pairs, "
          f"{len({r['channel'] for r in resc})} channel genes, {len({r['cascade'] for r in resc})} cascades")
    for name, n in collections.Counter(r["cascade"] for r in resc).most_common():
        print(f"  {n:3d}  {name}")
    return {"coverage": cov, "labels": labels, "curated_gof": curated_gof,
            "phenotypes": pheno, "enrichment": enr, "rescues": resc, "tested": tested,
            "alone_pairs": alone_pairs, "alone_changed": alone_changed}


def save(result: dict, path: str = "results/channel_gof.csv") -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "key", "value"])
        e = result["enrichment"]
        for k in ("channel_n", "channel_top", "channel_rate", "other_n", "other_top",
                  "other_rate", "p"):
            w.writerow(["enrichment", k, e[k]])
        for name, d in result["labels"].items():
            for k, v in d.items():
                w.writerow(["labels", f"{name}:{k}", v])
        w.writerow(["phenotypes", "rows", result["phenotypes"]["rows"]])
        w.writerow(["phenotypes", "genes", result["phenotypes"]["genes"]])
        for k, v in result["phenotypes"]["postMAX"].items():
            w.writerow(["phenotypes", f"postMAX:{k}", v])
        w.writerow(["agonist_alone", "pairs", result["alone_pairs"]])
        w.writerow(["agonist_alone", "changed", result["alone_changed"]])
        w.writerow(["rescues", "tested", result["tested"]])
        w.writerow(["rescues", "rescues", len(result["rescues"])])
        fh.write("\n")
        w.writerow(["cascade", "cascade_id", "reactions", "n_channels", "channels"])
        for row in result["coverage"]:
            w.writerow([row["cascade"], row["cascade_id"], row["reactions"],
                        row["n_channels"], row["channels"]])
        fh.write("\n")
        w.writerow(["cascade", "channel", "knockout", "wt_fires", "ko_fires", "rescued_fires"])
        for row in result["rescues"]:
            w.writerow([row["cascade"], row["channel"], row["knockout"],
                        row["wt_fires"], row["ko_fires"], row["rescued_fires"]])
    return Path(path)


if __name__ == "__main__":
    save(report())
