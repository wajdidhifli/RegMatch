"""Analyze verified 66 Mayo Clinic GBM PDXs + verified 3D organoids vs 42 CCLE cell lines.

Performs:
1. Reproducible CoRegNet Welch-t influence reconstruction for the 66 Mayo Clinic GBM PDXs
   (Vaubel et al., Clin Cancer Res 2020) and 22 paired 2-week GBM organoids (GSE141945 + GSE303683).
2. Cross-archetype comparison of variance inflation (SD ratio), 2D culture drift attenuation,
   and subtype coverage (especially Mesenchymal coverage across 2D vs 3D vs PDX).
3. Orthogonal genomic concordance test: do EGFR-amplified human GBM tumors (Gravendeel, Gill,
   Ivy_GAP) preferentially retrieve EGFR-amplified Mayo Clinic PDXs via regulatory influence?
4. Exports provenance-tagged verified PDX and Organoid influence libraries for optional app display.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.scripts.run_development_retrieval import influence, signed_targets
from scientific.scripts.run_locked_organoid_benchmark import _load_gse141945, _load_gse303683
from workflow_extensions import audited_pool, compute_extended_ras, patient_neighborhoods

OUT = ROOT / "scientific/reports/mayo_pdx_archetypes"
LIB_OUT = ROOT / "data/verified_archetypes"


def _compute_cohort_influence(expr_df, edges, atlas_raw):
    """Compute Welch-t influence over stored signed targets (min 2/side) and standardize to atlas scale."""
    centered = expr_df.sub(expr_df.mean(axis=1), axis=0)
    targets = signed_targets(edges, centered.index, atlas_raw.index)
    act = influence(centered, targets)
    # Reindex to all 539 atlas TFs; fill rare missing TFs with atlas raw median (documented explicitly)
    measured_tfs = act.index[act.notna().all(axis=1)]
    atlas_med = atlas_raw.median(axis=1)
    act_full = act.reindex(atlas_raw.index)
    for tf in act_full.index:
        act_full.loc[tf] = act_full.loc[tf].fillna(atlas_med.loc[tf])
    mu_a = atlas_raw.mean(axis=1)
    sd_a = atlas_raw.std(axis=1, ddof=0)
    act_z = act_full.sub(mu_a, axis=0).div(sd_a, axis=0)
    return act_full, act_z, len(measured_tfs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LIB_OUT.mkdir(parents=True, exist_ok=True)

    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    pmeta = pd.read_csv(ROOT / "patient_metadata.csv", index_col=0)
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")

    m_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    ccle_z, ccle_meta, _ = audited_pool(m_all, rmeta, excl)

    # 1. Load Mayo Clinic GBM PDX RNA-seq RPKM, Clinical, CNA, Mutations
    mayo_dir = ROOT / "data/external/mayo_pdx"
    rpkm = pd.read_csv(mayo_dir / "data_mrna_seq_rpkm.txt", sep="\t")
    rpkm = rpkm.dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm, a_min=0.0, a_max=None))

    clin_pat = pd.read_csv(mayo_dir / "data_clinical_patient.txt", sep="\t", comment="#").set_index("PATIENT_ID")
    clin_sam = pd.read_csv(mayo_dir / "data_clinical_sample.txt", sep="\t", comment="#").set_index("SAMPLE_ID")
    cna = pd.read_csv(mayo_dir / "data_cna.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")

    # Project Mayo PDXs into 539-TF influence space
    mayo_raw, mayo_z, mayo_n_tfs = _compute_cohort_influence(mayo_expr, edges, atlas_raw)
    print(f"Mayo PDX projected: {mayo_z.shape[1]} models, {mayo_n_tfs}/539 directly measured TFs.")

    # Project verified 2-week GBM Organoids (GSE141945 + GSE303683)
    expr_141, pairs_141, _ = _load_gse141945()
    expr_303, pairs_303, _ = _load_gse303683()
    org141_raw, org141_z, org141_n_tfs = _compute_cohort_influence(expr_141[pairs_141.organoid_candidate.tolist()], edges, atlas_raw)
    org303_raw, org303_z, org303_n_tfs = _compute_cohort_influence(expr_303[pairs_303.organoid_candidate.tolist()], edges, atlas_raw)
    org_z = pd.concat([org141_z, org303_z], axis=1)
    print(f"Verified 2wk Organoids projected: {org141_z.shape[1]} (GSE141945, {org141_n_tfs}/539 TFs) + {org303_z.shape[1]} (GSE303683, {org303_n_tfs}/539 TFs)")

    # 2. Cross-Archetype Variance Inflation, Subtype Coverage, & 2D Drift Attenuation
    patient_sd = float(atlas_norm.std(axis=0, ddof=0).median())
    ccle_drift_vec = ccle_z.mean(axis=1) - atlas_norm.mean(axis=1)
    top24_drift_tfs = list(ccle_drift_vec.nlargest(12).index) + list(ccle_drift_vec.nsmallest(12).index)

    archetypes = [
        ("2D Cell Line (CCLE, N=42)", ccle_z),
        ("3D Organoid (Verified GBO, N=22)", org_z),
        ("In-Vivo PDX (Mayo Clinic, N=66)", mayo_z),
    ]
    arch_rows = []
    drift_table = pd.DataFrame(index=top24_drift_tfs)
    for label, mat in archetypes:
        sd_ratio = float(mat.std(axis=0, ddof=0).median() / patient_sd)
        shift = mat.mean(axis=1) - atlas_norm.mean(axis=1)
        drift_table[label] = shift.loc[top24_drift_tfs]
        mean_abs_top24 = float(shift.loc[top24_drift_tfs].abs().mean())
        mean_abs_all = float(shift.abs().mean())
        # Peak CCC achievable per patient across the 1,612-patient atlas
        s_ccc = pd.DataFrame(
            {pid: compute_extended_ras(atlas_norm[pid], mat, method="ccc").values for pid in atlas_norm.columns},
            index=mat.columns,
        ).T
        peak_ccc = s_ccc.max(axis=1)
        # 15-NN reference patient neighborhood coverage across subtypes (specifically MES!)
        knn_nb = patient_neighborhoods(mat, atlas_norm, pmeta, schema="cRegMap.k7", k=15)
        mes_count = int((knn_nb["KNN_Neighborhood"] == "MES").sum())
        pn_count = int(knn_nb["KNN_Neighborhood"].isin(["PN", "PN-L"]).sum())
        cl_count = int(knn_nb["KNN_Neighborhood"].isin(["CL-A", "CL-B", "CL-C"]).sum())
        arch_rows.append({
            "Archetype": label,
            "N_Models": mat.shape[1],
            "Median_SD_Ratio": sd_ratio,
            "Mean_Abs_Shift_All539": mean_abs_all,
            "Mean_Abs_Shift_Top24_2DDrift": mean_abs_top24,
            "Mean_Peak_CCC": float(peak_ccc.mean()),
            "SD_Peak_CCC": float(peak_ccc.std()),
            "KNN_MES_Models": mes_count,
            "KNN_PN_Models": pn_count,
            "KNN_CL_Models": cl_count,
        })
    arch_df = pd.DataFrame(arch_rows)
    arch_df.to_csv(OUT / "archetype_summary.csv", index=False)
    drift_table.to_csv(OUT / "top24_drift_across_archetypes.csv")
    print("\n=== VERIFIED MULTI-ARCHETYPE COMPARISON ===")
    print(arch_df.round(4).to_string(index=False))

    # 3. Orthogonal Genomic Concordance: EGFR Amplification in Human Tumors vs Top-Matched Mayo PDX
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    egfr_status_patient = {}
    study_expr_map = {}
    for study, col, pos_vals, neg_vals in [
        ("Gravendeel", "EGFR_status", {"AMP", "Amplified", "Amp", "1", "Yes", "Positive"}, {"NON_AMP", "Not Amplified", "Normal", "WT", "0", "No", "Negative", "Non-amplified"}),
        ("Gill", "EGFR_Amp", {"Positive", "Yes", "Amp", "Amplified", "1", "TRUE", "True"}, {"Negative", "No", "WT", "Normal", "0", "FALSE", "False"}),
        ("Ivy_GAP", "EGFR_amplification", {"Yes", "Amp", "Amplified", "1", "TRUE", "True", "Positive"}, {"No", "WT", "Normal", "0", "FALSE", "False", "Negative"}),
    ]:
        ph = pd.read_csv(ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_phenotype.csv", index_col=0)
        ph.index = ph.index.astype(str)
        sub_l = links.query("study == @study")
        if col in ph.columns:
            for row in sub_l.itertuples():
                sid_str = str(row.source_sample_id)
                if sid_str in ph.index:
                    v = str(ph.loc[sid_str, col]).strip()
                    if v in pos_vals:
                        egfr_status_patient[row.atlas_id] = (1, study, sid_str)
                    elif v in neg_vals:
                        egfr_status_patient[row.atlas_id] = (0, study, sid_str)
        ex_path = ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_expression.csv.gz"
        if ex_path.exists():
            ex = pd.read_csv(ex_path, index_col=0)
            ex.columns = ex.columns.astype(str)
            study_expr_map[study] = ex

    mayo_cna_models = [c for c in mayo_z.columns if c in cna.columns]
    egfr_mayo = (pd.to_numeric(cna.loc["EGFR", mayo_cna_models], errors="coerce") >= 2).astype(int)
    valid_egfr_pids = [pid for pid in egfr_status_patient if pid in atlas_norm.columns]

    genomic_rows = []
    if len(valid_egfr_pids) >= 20 and egfr_mayo.sum() > 0:
        for meth in ["ccc", "pearson", "spearman", "salience_weighted", "culture_debiased"]:
            s_pdx = pd.DataFrame(
                {pid: compute_extended_ras(atlas_norm[pid], mayo_z[mayo_cna_models], method=meth).values for pid in valid_egfr_pids},
                index=mayo_cna_models,
            ).T
            top1_pdx = s_pdx.idxmax(axis=1)
            y_true = np.array([egfr_status_patient[pid][0] for pid in valid_egfr_pids])
            y_pred = np.array([int(egfr_mayo.loc[top1_pdx[pid]]) for pid in valid_egfr_pids])
            a = int(((y_true == 1) & (y_pred == 1)).sum())
            b = int(((y_true == 1) & (y_pred == 0)).sum())
            c = int(((y_true == 0) & (y_pred == 1)).sum())
            d = int(((y_true == 0) & (y_pred == 0)).sum())
            or_val, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
            top3_rate_pos = float(np.mean([egfr_mayo.loc[s_pdx.loc[pid].nlargest(3).index].mean() for pid in valid_egfr_pids if egfr_status_patient[pid][0] == 1]))
            top3_rate_neg = float(np.mean([egfr_mayo.loc[s_pdx.loc[pid].nlargest(3).index].mean() for pid in valid_egfr_pids if egfr_status_patient[pid][0] == 0]))
            genomic_rows.append({
                "Method": f"RegMatch Influence ({meth})",
                "N_Tumors_Assayed": len(valid_egfr_pids),
                "Patient_EGFR_Amp_N": int(y_true.sum()),
                "Mayo_EGFR_Amp_Prevalence": float(egfr_mayo.mean()),
                "Top1_AmpRate_in_EGFRamp_Patients": float(a / max(a + b, 1)),
                "Top1_AmpRate_in_EGFRwt_Patients": float(c / max(c + d, 1)),
                "Odds_Ratio": float(or_val),
                "Fisher_PVal": float(p_fish),
                "Top3_AmpRate_Pos": top3_rate_pos,
                "Top3_AmpRate_Neg": top3_rate_neg,
            })

        # Add cross-platform Raw mRNA & Cohort-Z mRNA comparators on shared genes
        common_genes = set(mayo_expr.index)
        for st_ex in study_expr_map.values():
            common_genes &= set(st_ex.index)
        common_genes = sorted(common_genes)
        mayo_expr_c = mayo_expr.loc[common_genes, mayo_cna_models]
        mayo_expr_z = mayo_expr_c.sub(mayo_expr_c.mean(axis=1), axis=0).div(mayo_expr_c.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
        study_expr_z_map = {
            st: ex.loc[common_genes].sub(ex.loc[common_genes].mean(axis=1), axis=0).div(ex.loc[common_genes].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
            for st, ex in study_expr_map.items()
        }
        for mode in ["Raw mRNA (Pearson)", "Cohort-Z mRNA (Pearson)"]:
            top1_preds, top3_pos, top3_neg, y_trues = [], [], [], []
            for pid in valid_egfr_pids:
                lbl, st, sid = egfr_status_patient[pid]
                if st not in study_expr_map or sid not in study_expr_map[st].columns:
                    continue
                if mode.startswith("Raw"):
                    q = study_expr_map[st].loc[common_genes, sid].to_numpy(dtype=float)
                    M = mayo_expr_c.to_numpy(dtype=float)
                else:
                    q = study_expr_z_map[st][sid].to_numpy(dtype=float)
                    M = mayo_expr_z.to_numpy(dtype=float)
                # Pearson correlation across common_genes
                qc = q - q.mean()
                Mc = M - M.mean(axis=0, keepdims=True)
                r = (qc[:, None] * Mc).sum(axis=0) / (np.linalg.norm(qc) * np.linalg.norm(Mc, axis=0) + 1e-12)
                order = np.argsort(-r)
                top1_preds.append(int(egfr_mayo.iloc[order[0]]))
                y_trues.append(lbl)
                if lbl == 1:
                    top3_pos.append(float(egfr_mayo.iloc[order[:3]].mean()))
                else:
                    top3_neg.append(float(egfr_mayo.iloc[order[:3]].mean()))
            yt = np.array(y_trues)
            yp = np.array(top1_preds)
            a = int(((yt == 1) & (yp == 1)).sum())
            b = int(((yt == 1) & (yp == 0)).sum())
            c = int(((yt == 0) & (yp == 1)).sum())
            d = int(((yt == 0) & (yp == 0)).sum())
            or_val, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
            genomic_rows.append({
                "Method": mode,
                "N_Tumors_Assayed": len(yt),
                "Patient_EGFR_Amp_N": int(yt.sum()),
                "Mayo_EGFR_Amp_Prevalence": float(egfr_mayo.mean()),
                "Top1_AmpRate_in_EGFRamp_Patients": float(a / max(a + b, 1)),
                "Top1_AmpRate_in_EGFRwt_Patients": float(c / max(c + d, 1)),
                "Odds_Ratio": float(or_val),
                "Fisher_PVal": float(p_fish),
                "Top3_AmpRate_Pos": float(np.mean(top3_pos)),
                "Top3_AmpRate_Neg": float(np.mean(top3_neg)),
            })

        gen_df = pd.DataFrame(genomic_rows)
        gen_df.to_csv(OUT / "mayo_egfr_genomic_concordance.csv", index=False)
        print("\n=== ORTHOGONAL GENOMIC CONCORDANCE: PATIENT EGFR AMP -> MAYO PDX EGFR AMP ===")
        print(gen_df[["Method", "N_Tumors_Assayed", "Top1_AmpRate_in_EGFRamp_Patients", "Top1_AmpRate_in_EGFRwt_Patients", "Top3_AmpRate_Pos", "Top3_AmpRate_Neg", "Odds_Ratio", "Fisher_PVal"]].round(4).to_string(index=False))

    # 4. Export verified PDX and GSE141945 Organoid libraries cleanly for optional app toggle
    mayo_meta_rows = []
    for sid in mayo_z.columns:
        pid = clin_sam.loc[sid, "PATIENT_ID"] if sid in clin_sam.index else sid
        who = clin_pat.loc[pid, "WHO_CLASS"] if pid in clin_pat.index else "Unknown"
        egfr_flag = "Amplified" if (sid in egfr_mayo.index and egfr_mayo.loc[sid] == 1) else "Not Amplified"
        mayo_meta_rows.append({
            "Model": sid,
            "Model_Type": "PDX",
            "Source": "Mayo Clinic PDX (Vaubel et al. 2020; reconstructed RNA-seq influence)",
            "Study": "gbm_mayo_pdx_sarkaria_2019",
            "WHO_Class": str(who),
            "EGFR_CNA": egfr_flag,
        })
    org_meta_rows = []
    for sid in org141_z.columns:
        org_meta_rows.append({
            "Model": sid,
            "Model_Type": "Organoid",
            "Source": "Jacob et al. Cell 2020 GBO 2wk (reconstructed RNA-seq influence)",
            "Study": "GSE141945",
            "WHO_Class": "GBM Organoid (2wk)",
            "EGFR_CNA": "See WES GSE141944",
        })
    verified_ext_z = pd.concat([mayo_z, org141_z], axis=1)
    verified_ext_meta = pd.DataFrame(mayo_meta_rows + org_meta_rows).set_index("Model")
    verified_ext_z.to_csv(LIB_OUT / "verified_pdx_organoid_baselines.csv")
    verified_ext_meta.to_csv(LIB_OUT / "verified_pdx_organoid_metadata.csv")
    print(f"\nExported verified PDX ({mayo_z.shape[1]}) + Organoid ({org141_z.shape[1]}) panel to {LIB_OUT}")


if __name__ == "__main__":
    main()
