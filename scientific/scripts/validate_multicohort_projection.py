"""Multi-cohort held-out expression-to-influence projection benchmark across GlioVis platforms.

Evaluates held-out projection across RNA-seq (Gill, Bao) and microarray (Rembrandt, TCGA_GBM)
cohorts, comparing (1) measured-only min2, (2) R2-supplemented min5, and (3) R2-supplemented +
LatNet expression imputation, measuring both profile agreement and downstream ranking stability
under CCC, Pearson, Spearman, and Salience-Weighted metrics.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.metrics import paired_profile_metrics, ranking_agreement, sha256
from scientific.reconstruction.identifiers import restore_R_names
from scientific.reconstruction.latnet import fit_prediction, members, median_fallback
from scientific.scripts.validate_heldout_projection import freeze_targets, activity
from workflow_extensions import audited_pool, compute_extended_ras

REPORT = ROOT / "scientific/reports/published_pipeline"
OUT = ROOT / "scientific/reports/multicohort_projection"
SEED = 20261115


def _activity_min2(centered, edges, features):
    rows = {}
    measured = set(centered.index)
    for tf, grp in edges[edges.regulator.isin(features)].groupby("regulator", sort=False):
        act = sorted(set(grp.loc[grp.sign.eq(1), "target"]) & measured)
        rep = sorted(set(grp.loc[grp.sign.eq(-1), "target"]) & measured)
        if min(len(act), len(rep)) >= 2:
            rows[tf] = ttest_ind(centered.loc[act].to_numpy(), centered.loc[rep].to_numpy(),
                                 axis=0, equal_var=False).statistic
    return pd.DataFrame(rows, index=centered.columns).T.reindex(features).replace([np.inf, -np.inf], np.nan)


def _impute_missing_with_latnet(expr_centered, fit_cols, test_cols, programs, ccle_z, ccle_sha):
    """Impute missing network targets using CCLE-fitted LatNet on standardized gene expression."""
    # Standardize query expression gene-wise using training cohort mean/SD to match CCLE Z-scale
    fit_sub = expr_centered[fit_cols]
    sd = fit_sub.std(axis=1, ddof=0).replace(0.0, np.nan)
    expr_z = expr_centered.div(sd, axis=0).replace([np.inf, -np.inf], np.nan)
    measured = set(expr_z.index[expr_z.notna().all(axis=1)])
    ccle_genes = set(ccle_z.index)
    donors_ccle = {c: c for c in ccle_z.columns}

    imputed_rows = {}
    for row in programs.itertuples():
        target = str(row.Target)
        if target in measured or target not in ccle_genes:
            continue
        act, rep = members(row.coact), members(row.corep)
        preds = act + rep
        if not preds or not set(preds).issubset(measured) or not set(preds).issubset(ccle_genes):
            continue
        if len(set(preds)) != len(preds):
            continue
        try:
            model = fit_prediction(
                {"Target": target, "coact": row.coact, "corep": row.corep},
                ccle_z,
                donors=donors_ccle,
                domain="gene_z_standardized",
                reference_sha256=ccle_sha,
            )
            pred_z = model.predict(expr_z.loc[list(preds)], domain="gene_z_standardized")
            # Rescale back to typical cohort gene SD (median measured SD in fit set)
            med_sd = float(sd.dropna().median())
            imputed_rows[target] = pred_z * med_sd
        except Exception:
            continue
    if not imputed_rows:
        return expr_centered, 0
    imp_df = pd.DataFrame.from_dict(imputed_rows, orient="index", columns=expr_centered.columns)
    combined = pd.concat([expr_centered, imp_df], axis=0)
    return combined, len(imputed_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(REPORT / "R_name_registry.csv", keep_default_na=False)
    links = pd.read_csv(REPORT / "gliovis/atlas_sample_links.csv")
    atlas = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    ccle = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv", index_col=0)
    ccle_sha = sha256(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv")
    c_sd = ccle.std(axis=1, ddof=0).replace(0.0, np.nan)
    ccle_z = ccle.sub(ccle.mean(axis=1), axis=0).div(c_sd, axis=0).dropna()
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")
    programs = pd.read_csv(REPORT / "stored_regulatory_programs.csv")

    models_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    models_clean, _, _ = audited_pool(models_all, rmeta, excl)
    # Recover raw CCLE model influences once
    models_raw_all = models_clean.mul(atlas.std(axis=1, ddof=0), axis=0).add(atlas.mean(axis=1), axis=0)

    cohorts = [
        ("Gill", "RNA-seq", "Patient_ID"),
        ("Bao", "RNA-seq", None),
        ("Rembrandt", "Microarray (GPL570)", None),
        ("TCGA_GBM", "Microarray (Agilent)", None),
    ]

    rows = []
    for study, platform, donor_col in cohorts:
        raw_expr = pd.read_csv(REPORT / f"gliovis/{study}_expression.csv.gz", index_col=0)
        expr, _ = restore_R_names(raw_expr, reg)
        expr = expr.loc[np.isfinite(expr.to_numpy(dtype=float)).all(axis=1)]
        sub_links = links.query("study == @study").copy()
        if donor_col:
            pheno = pd.read_csv(REPORT / f"gliovis/{study}_phenotype.csv", index_col=0)
            sub_links["group"] = sub_links["source_sample_id"].map(pheno[donor_col]).astype(str)
        else:
            sub_links["group"] = sub_links["atlas_id"].astype(str)

        groups = sorted(sub_links["group"].unique(), key=lambda g: hashlib.sha256(f"{SEED}:{study}:{g}".encode()).hexdigest())
        held_groups = set(groups[:max(1, len(groups) // 4)])
        fit_df = sub_links[~sub_links["group"].isin(held_groups)]
        test_df = sub_links[sub_links["group"].isin(held_groups)]

        fit_cols = fit_df["source_sample_id"].tolist()
        test_cols = test_df["source_sample_id"].tolist()
        means = expr[fit_cols].mean(axis=1)
        centered = expr[fit_cols + test_cols].sub(means, axis=0)

        # Variant 1: Measured-only min2
        fit_act_m2 = _activity_min2(centered[fit_cols], edges, atlas.index)
        test_act_m2 = _activity_min2(centered[test_cols], edges, atlas.index)

        # Variant 2: R2-supplemented min5 (no LatNet)
        t_r2 = freeze_targets(edges, atlas.index, set(centered.index), ccle)
        fit_act_r2 = activity(centered[fit_cols], t_r2, atlas.index)
        test_act_r2 = activity(centered[test_cols], t_r2, atlas.index)

        # Variant 3: LatNet + R2-supplemented min5
        centered_lat, n_lat = _impute_missing_with_latnet(centered, fit_cols, test_cols, programs, ccle_z, ccle_sha)
        t_lat = freeze_targets(edges, atlas.index, set(centered_lat.index), ccle)
        fit_act_lat = activity(centered_lat[fit_cols], t_lat, atlas.index)
        test_act_lat = activity(centered_lat[test_cols], t_lat, atlas.index)

        for variant, fa, ta, n_imp in [
            ("Measured-only (min2)", fit_act_m2, test_act_m2, 0),
            ("R2-supplemented (min5)", fit_act_r2, test_act_r2, 0),
            ("LatNet + R2-supplemented (min5)", fit_act_lat, test_act_lat, n_lat),
        ]:
            supported = fa.index[fa.notna().any(axis=1)]
            proj, _, _ = median_fallback(
                ta.loc[supported], fa.loc[supported],
                training_donors=fit_df["group"].tolist(),
                evaluation_donors=test_df["group"].tolist(),
            )
            proj.columns = test_df["atlas_id"].tolist()
            expected = atlas.loc[supported, proj.columns]
            pm = paired_profile_metrics(expected, proj)

            # Standardize both expected and projected using global atlas population stats on supported TFs
            mu_a = atlas.loc[supported].mean(axis=1)
            sd_a = atlas.loc[supported].std(axis=1, ddof=0)
            exp_z = expected.sub(mu_a, axis=0).div(sd_a, axis=0)
            prj_z = proj.sub(mu_a, axis=0).div(sd_a, axis=0)
            gal_z = models_raw_all.loc[supported].sub(mu_a, axis=0).div(sd_a, axis=0)

            metric_ranks = {}
            for m_name in ["ccc", "pearson", "spearman", "salience_weighted"]:
                s_exp = pd.DataFrame({c: compute_extended_ras(exp_z[c], gal_z, method=m_name).values for c in exp_z.columns}, index=gal_z.columns).T
                s_prj = pd.DataFrame({c: compute_extended_ras(prj_z[c], gal_z, method=m_name).values for c in prj_z.columns}, index=gal_z.columns).T
                ra = ranking_agreement(s_exp, s_prj, k=5)
                metric_ranks[m_name] = (float(ra.top1_preserved.mean()), float(ra.topk_overlap.mean()), float(ra.rank_spearman.median()))

            rows.append({
                "Study": study,
                "Platform": platform,
                "Variant": variant,
                "Fit_Samples": len(fit_cols),
                "Heldout_Samples": len(test_cols),
                "TFs_Supported": len(supported),
                "LatNet_Imputed_Genes": n_imp,
                "Median_Pearson": float(pm.pearson.median()),
                "Median_CCC": float(pm.ccc.median()),
                "Mean_MAE": float(pm.mae.mean()),
                "Top1_CCC": 100.0 * metric_ranks["ccc"][0],
                "Top5_CCC": 100.0 * metric_ranks["ccc"][1],
                "RankSpearman_CCC": metric_ranks["ccc"][2],
                "Top1_Spearman": 100.0 * metric_ranks["spearman"][0],
                "Top5_Spearman": 100.0 * metric_ranks["spearman"][1],
                "Top1_Salience": 100.0 * metric_ranks["salience_weighted"][0],
            })
            print(f"{study:10s} | {variant:32s} | TFs={len(supported):3d} (LatNet={n_imp:4d}) | r={pm.pearson.median():.3f} CCC={pm.ccc.median():.3f} | Top1(CCC)={100*metric_ranks['ccc'][0]:5.1f}% Top5={100*metric_ranks['ccc'][1]:5.1f}% RankRho={metric_ranks['ccc'][2]:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    print("\nSaved multi-cohort projection summary to", OUT / "summary.csv")


if __name__ == "__main__":
    main()
