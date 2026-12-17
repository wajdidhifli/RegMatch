"""Exploratory GSE141945-only retrieval. Uses no external profiles or outcomes."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scientific.metrics import score_matrix, sha256
from scientific.retrieval_metrics import donor_outcomes, donor_permutation, paired_mrr_difference

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scientific/reports/development_retrieval"
METHODS = ("ccc", "pearson", "cosine", "euclidean")


def similarity(query, gallery, metric):
    if metric in {"ccc", "pearson"}:
        return score_matrix(query, gallery, metric).iloc[0].to_numpy()
    a = query.to_numpy()[:, 0]
    b = gallery.to_numpy()
    if metric == "euclidean":
        return -np.linalg.norm(b - a[:, None], axis=0)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b, axis=0))


def signed_targets(edges, genes, features):
    location = {gene: idx for idx, gene in enumerate(genes)}
    targets = {}
    for tf, group in edges[edges.regulator.isin(features)].groupby("regulator"):
        sides = [
            [location[g] for g in sorted(set(group.loc[group.sign.eq(sign), "target"]))
             if g in location]
            for sign in (1, -1)
        ]
        if min(map(len, sides)) >= 2:
            targets[tf] = sides
    return targets


def influence(expression, targets):
    values = expression.to_numpy()
    rows = {}
    for tf, (up, down) in targets.items():
        a, b = values[up], values[down]
        variance = a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b)
        rows[tf] = np.divide(a.mean(axis=0) - b.mean(axis=0), np.sqrt(variance),
                             out=np.full(values.shape[1], np.nan), where=variance > 0)
    return pd.DataFrame.from_dict(rows, orient="index", columns=expression.columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", type=int, choices=[2, 4, 12], default=2)
    parser.add_argument("--common-late-panel", action="store_true",
                        help="Restrict every time point to donors with all three organoid profiles")
    parser.add_argument("--top-tfs", action="store_true",
                        help="Run the query-specific absolute-influence feature sensitivity")
    args = parser.parse_args()
    out = OUT if args.weeks == 2 and not args.common_late_panel else OUT / (
        f"{args.weeks}wk_" + ("common" if args.common_late_panel else "available"))
    if args.top_tfs:
        out = OUT / "top_tfs" / out.relative_to(OUT)
    paths = {
        "counts": ROOT / "data/external/GSE141945/GSE141945_RNAseq.counts.csv.gz",
        "metadata": ROOT / "data/external/GSE141945/GSE141945_RNAseq.metadata.csv.gz",
        "manifest": ROOT / "scientific/manifests/paired_donors.csv",
        "network": ROOT / "scientific/reports/g1/r_assets/network_edges.csv",
        "features": ROOT / "patient_influence_full.csv",
        "code": Path(__file__),
        "endpoints": ROOT / "scientific/retrieval_metrics.py",
    }
    manifest = pd.read_csv(paths["manifest"]).query('study == "GSE141945"')
    pairs = manifest.dropna(subset=["query_candidate", "organoid_candidate"]).set_index("donor")
    metadata = pd.read_csv(paths["metadata"], index_col=0)
    if not metadata.index.is_unique:
        raise ValueError("Duplicate sample metadata")
    region = metadata.loc[pairs.query_candidate, "Patient"].to_numpy()
    pairs["region_key"] = region
    for weeks in (2, 4, 12):
        timepoint = f"{weeks}wk"
        models = metadata[metadata.Timepoint.eq(timepoint)]
        if models.Patient.duplicated().any():
            raise ValueError(f"Ambiguous {timepoint} sample within donor region")
        pairs[timepoint] = pairs.region_key.map(pd.Series(models.index, index=models.Patient))
    if args.common_late_panel:
        pairs = pairs.dropna(subset=["2wk", "4wk", "12wk"])
    pairs = pairs.dropna(subset=[f"{args.weeks}wk"]).copy()
    pairs["organoid_candidate"] = pairs[f"{args.weeks}wk"]
    if len(pairs) < 2:
        raise ValueError("Too few matched pairs")
    counts = pd.read_csv(paths["counts"], index_col=0)
    samples = [*pairs.query_candidate, *pairs.organoid_candidate]
    counts = counts[samples]
    if (not counts.columns.is_unique
            or not np.isfinite(counts).to_numpy().all() or (counts < 0).to_numpy().any()
            or (counts.sum() <= 0).any()):
        raise ValueError("Invalid count matrix")
    # Sample-local library-size normalization, with no gallery or query fitting.
    expression = np.log2(1 + counts.div(counts.sum()) * 1e6)
    # Ambiguous spreadsheet-converted labels cannot be assigned gene identities.
    rejected = counts.index.duplicated(keep=False) | counts.index.str.fullmatch(
        r"\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", flags=re.IGNORECASE)
    expression = expression.loc[~rejected]
    features = pd.read_csv(paths["features"], usecols=[0], index_col=0).index
    edges = pd.read_csv(paths["network"])
    network_targets = set(edges.loc[edges.regulator.isin(features), "target"])
    tables = {}
    coverage = []
    for donor, pair in pairs.iterrows():
        training = pairs.drop(index=donor).query_candidate
        fit = expression[training]
        genes = fit.index[fit.var(axis=1) > 0]
        centered = expression.loc[genes].sub(fit.loc[genes].mean(axis=1), axis=0)
        targets = signed_targets(edges, genes, features)
        activities = influence(centered, targets)
        observed_fit = activities[training]
        medians = observed_fit.median(axis=1)
        supported = medians.dropna().index
        activities = activities.loc[supported]
        fills = int(activities[[pair.query_candidate, *pairs.organoid_candidate]].isna().sum().sum())
        activities = activities.T.fillna(medians.loc[supported]).T
        tf_genes = genes.intersection(features)
        coverage.append({"donor": donor, "expression_genes": len(genes),
                         "regulator_mrna_genes": len(tf_genes),
                         "network_target_genes": len(genes.intersection(network_targets)), "influence_features": len(supported),
                         "query_and_gallery_fills": fills})
        representations = {
            "expression": centered,
            "tf_mrna": centered.loc[tf_genes],
            "network_target_mrna": centered.loc[genes.intersection(network_targets)],
            "influence": activities,
        }
        if args.top_tfs:
            # Select once from the query alone. The shared universe allows a
            # like-for-like comparison of influence and regulator expression.
            shared_tfs = activities.index.intersection(tf_genes)
            observed_query = activities.loc[shared_tfs, pair.query_candidate]
            ranked = observed_query.abs().sort_values(ascending=False, kind="stable").index
            for k in (10, 25, 50, 100, 200):
                if len(ranked) < k:
                    raise ValueError(f"{donor}: fewer than {k} shared TFs")
                selected = ranked[:k]
                representations[f"influence_top_{k}"] = activities.loc[selected]
                representations[f"tf_mrna_top_{k}"] = centered.loc[selected]
        for label, frame in representations.items():
            query = frame[[pair.query_candidate]]
            gallery = frame[pairs.organoid_candidate]
            for metric in (("ccc",) if "_top_" in label else METHODS):
                key = (label, metric)
                table = tables.setdefault(key, pd.DataFrame(index=pairs.index, columns=pairs.index,
                                                             dtype=float))
                table.loc[donor] = similarity(query, gallery, metric)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(out / "fold_coverage.csv", index=False)
    pairs.to_csv(out / "exploratory_pairs.csv")
    outcomes = {key: donor_outcomes(value) for key, value in tables.items()}
    joined = pd.concat(outcomes, names=["representation", "metric", "donor"])
    joined.to_csv(out / "donor_outcomes.csv")
    summary = joined.groupby(level=[0, 1]).mean().rename(columns={"reciprocal_rank": "mrr"})
    summary["median_normalized_rank"] = joined.groupby(level=[0, 1]).normalized_rank.median()
    summary.to_csv(out / "summary.csv")
    permutations = {f"{rep}/{metric}": donor_permutation(scores)
                    for (rep, metric), scores in tables.items()}
    contrasts = {metric: paired_mrr_difference(outcomes["influence", metric].reciprocal_rank,
                                                outcomes["expression", metric].reciprocal_rank)
                 for metric in METHODS}
    network_contrasts = {
        f"{rep}/{metric}": paired_mrr_difference(outcomes[rep, metric].reciprocal_rank,
                                                outcomes["expression", metric].reciprocal_rank)
        for rep in ("tf_mrna", "network_target_mrna") for metric in METHODS
    }
    top_contrasts = {
        str(k): {
            "influence_top_vs_full_influence": paired_mrr_difference(
                outcomes[f"influence_top_{k}", "ccc"].reciprocal_rank,
                outcomes["influence", "ccc"].reciprocal_rank),
            "influence_top_vs_matched_tf_mrna": paired_mrr_difference(
                outcomes[f"influence_top_{k}", "ccc"].reciprocal_rank,
                outcomes[f"tf_mrna_top_{k}", "ccc"].reciprocal_rank),
            "influence_top_vs_full_expression": paired_mrr_difference(
                outcomes[f"influence_top_{k}", "ccc"].reciprocal_rank,
                outcomes["expression", "ccc"].reciprocal_rank),
        }
        for k in (10, 25, 50, 100, 200)
    } if args.top_tfs else {}
    details = {
        "status": "exploratory development with unresolved donor IDH; not the primary benchmark",
        "representation": "within-study log2(CPM+1), training tumor means, stored signed targets (minimum 2 per sign), Welch statistics, training influence medians",
        "rejected_ambiguous_gene_rows": counts.index[rejected].tolist(),
        "weeks": args.weeks, "common_late_panel": args.common_late_panel,
        "pairs": len(pairs), "random_mrr": float(np.mean(1 / np.arange(1, len(pairs) + 1))),
        "random_recall_at_1": 1 / len(pairs), "random_recall_at_3": 3 / len(pairs),
        "same_metric_influence_vs_expression": contrasts, "donor_permutation": permutations,
        "network_selected_expression_vs_full_expression": network_contrasts,
        "top_tf_sensitivity": top_contrasts,
        "top_tf_rule": "query-only absolute influence; TFs shared with mRNA; CCC; no K selected" if args.top_tfs else None,
        "external_run": False, "final_lock": False,
        "sha256": {name: sha256(path) for name, path in paths.items()},
    }
    (out / "analysis.json").write_text(json.dumps(details, indent=2) + "\n")
    print(summary[["mrr", "recall_at_1", "recall_at_3"]].round(4))
    print("Paired CCC contrast:", contrasts["ccc"])


if __name__ == "__main__":
    main()
