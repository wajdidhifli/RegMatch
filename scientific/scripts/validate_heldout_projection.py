"""One donor-held-out Gill reconstruction with frozen targets and medians."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from scientific.metrics import (assert_donor_disjoint, paired_profile_metrics,
                                ranking_agreement, score_matrix, sha256)
from scientific.reconstruction.identifiers import restore_R_names
from scientific.reconstruction.latnet import median_fallback

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "scientific/reports/published_pipeline"
OUT = ROOT / "scientific/reports/heldout_projection"
SEED = 20261115


def freeze_targets(edges, features, measured, ccle):
    """Retain measured signed edges and supplement shortages with CCLE pair fits."""
    universe = sorted(set(edges.target) & set(ccle.index) & measured)
    expression = ccle.loc[universe].to_numpy(dtype=float)
    expression -= expression.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(expression, axis=1)
    records = []
    for tf in features:
        original = edges[edges.regulator.eq(tf)]
        occupied = set(original.target) | {tf}
        correlation = np.zeros(len(universe))
        if tf in ccle.index:
            predictor = ccle.loc[tf].to_numpy(dtype=float, copy=True)
            predictor -= predictor.mean()
            denominator = norms * np.linalg.norm(predictor)
            correlation = np.divide(expression @ predictor, denominator,
                                    out=correlation, where=denominator > 0)
        for sign in (1, -1):
            retained = sorted(set(original.loc[original.sign.eq(sign), "target"]) & measured)
            records.extend((tf, sign, gene, "stored", None) for gene in retained)
            candidates = [(gene, value ** 2) for gene, value in zip(universe, correlation)
                          if gene not in occupied and sign * value > 0]
            candidates.sort(key=lambda pair: (-pair[1], pair[0]))
            for gene, r2 in candidates[:max(0, 5 - len(retained))]:
                records.append((tf, sign, gene, "CCLE_pairwise_candidate", r2))
                occupied.add(gene)
    return pd.DataFrame(records, columns=["regulator", "sign", "target", "source", "r2"])


def activity(centered, targets, features):
    rows = {}
    for tf, edges in targets.groupby("regulator", sort=False):
        act = edges.loc[edges.sign.eq(1), "target"]
        rep = edges.loc[edges.sign.eq(-1), "target"]
        if min(len(act), len(rep)) >= 5:
            rows[tf] = ttest_ind(centered.loc[act].to_numpy(), centered.loc[rep].to_numpy(),
                                 axis=0, equal_var=False).statistic
    return pd.DataFrame(rows, index=centered.columns).T.reindex(features).replace(
        [np.inf, -np.inf], np.nan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "expression": REPORT / "gliovis/Gill_expression.csv.gz",
        "phenotype": REPORT / "gliovis/Gill_phenotype.csv",
        "links": REPORT / "gliovis/atlas_sample_links.csv",
        "registry": REPORT / "R_name_registry.csv",
        "ccle": ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv",
        "network": ROOT / "scientific/reports/g1/r_assets/network_edges.csv",
        "atlas": ROOT / "patient_influence_full.csv",
        "models": ROOT / "reference_models_baselines.csv",
        "code": Path(__file__),
    }
    registry = pd.read_csv(paths["registry"], keep_default_na=False)
    expression, _ = restore_R_names(pd.read_csv(paths["expression"], index_col=0), registry)
    phenotype = pd.read_csv(paths["phenotype"], index_col=0)
    links = pd.read_csv(paths["links"]).query('study == "Gill"').copy()
    links["donor"] = links.source_sample_id.map(phenotype.Patient_ID)
    if links.donor.isna().any() or links.atlas_id.duplicated().any():
        raise ValueError("Gill holdout requires complete donor and unique atlas linkage")
    donors = sorted(links.donor.unique(), key=lambda d: hashlib.sha256(
        f"{SEED}:{d}".encode()).hexdigest())
    heldout = donors[:max(1, len(donors) // 4)]
    links["split"] = np.where(links.donor.isin(heldout), "heldout", "fit")
    fit = links.query('split == "fit"')
    test = links.query('split == "heldout"')
    assert_donor_disjoint(fit.donor.tolist(), test.donor.tolist())
    links.to_csv(OUT / "split.csv", index=False)
    atlas = pd.read_csv(paths["atlas"], index_col=0)
    ccle = pd.read_csv(paths["ccle"], index_col=0)
    targets = freeze_targets(pd.read_csv(paths["network"]), atlas.index,
                             set(expression.index), ccle)
    targets.to_csv(OUT / "frozen_targets.csv", index=False)
    means = expression[fit.source_sample_id].mean(axis=1)
    means.to_csv(OUT / "frozen_gene_means.csv", header=["mean"])
    fit_activity = activity(expression[fit.source_sample_id].sub(means, axis=0),
                            targets, atlas.index)
    supported = fit_activity.index[fit_activity.notna().any(axis=1)]
    test_activity = activity(expression[test.source_sample_id].sub(means, axis=0),
                             targets, atlas.index)
    projected, mask, medians = median_fallback(
        test_activity.loc[supported], fit_activity.loc[supported],
        training_donors=fit.donor.tolist(), evaluation_donors=test.donor.tolist())
    medians.to_csv(OUT / "frozen_influence_medians.csv", header=["median"])
    projected.columns = mask.columns = test.atlas_id
    projected.to_csv(OUT / "heldout_influence.csv")
    mask.to_csv(OUT / "heldout_median_mask.csv")
    expected = atlas.loc[supported, projected.columns]
    numeric = paired_profile_metrics(expected, projected)
    numeric.to_csv(OUT / "profile_agreement.csv")
    (projected - expected).mean(axis=1).to_csv(OUT / "regulator_bias.csv", header=["mean_error"])
    models = pd.read_csv(paths["models"], index_col=0).loc[supported]
    # Fit the audit scale on stored training patients only. Convert the legacy
    # already-standardized gallery back to raw influence using its published-asset
    # construction statistics before applying this audit scaler.
    legacy = atlas.loc[supported]
    fit_ref = legacy[fit.atlas_id]
    std = fit_ref.std(axis=1, ddof=0)
    if (std <= 0).any():
        raise ValueError("Undefined audit scaler")
    models_raw = models.mul(legacy.std(axis=1, ddof=0), axis=0).add(legacy.mean(axis=1), axis=0)

    def standardize(frame):
        return frame.sub(fit_ref.mean(axis=1), axis=0).div(std, axis=0)

    gallery = standardize(models_raw)
    same_subset = score_matrix(standardize(expected), gallery)
    candidate = score_matrix(standardize(projected), gallery)
    ranks = ranking_agreement(same_subset, candidate)
    ranks.to_csv(OUT / "ranking_agreement.csv")
    summary = {
        "candidate": "Fixed Gill assay target availability; signed CCLE pairwise R2 supplementation; Gill training means and residual medians",
        "status": "diagnostic candidate; published-space compatibility unresolved",
        "fit_donors": fit.donor.nunique(), "heldout_donors": test.donor.nunique(),
        "fit_profiles": len(fit), "heldout_profiles": len(test),
        "TFs_compared": len(supported), "TFs_requested": len(atlas),
        "missing_TFs": atlas.index.difference(supported).tolist(),
        "added_memberships": int(targets.source.eq("CCLE_pairwise_candidate").sum()),
        "median_filled_values": int(mask.to_numpy().sum()),
        "median_pearson": numeric.pearson.median(), "median_ccc": numeric.ccc.median(),
        "mean_mae": numeric.mae.mean(), "maximum_abs_error": numeric.max_absolute_error.max(),
        "top1_preservation": ranks.top1_preserved.mean(), "top5_overlap": ranks.topk_overlap.mean(),
        "median_rank_spearman": ranks.rank_spearman.median(),
        "gallery_note": "Fixed legacy CCLE gallery; compares projected and stored queries on identical features; no rebuilt CCLE projection",
        "source_sha256": {name: sha256(path) for name, path in paths.items()},
        "external_retrieval_run": False,
        "synthetic_or_query_refitting": False,
        "expression_imputation": "none; fixed observed-target candidate",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"source_sha256", "missing_TFs"}}, indent=2))


if __name__ == "__main__":
    main()
