"""Focused extensions to the baseline RegMatch workflow; scoring is delegated to core.

No alternative representation, expression-led ranking or new normalization is used.
"""

from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
import pandas as pd
from core import compute_ras


def file_signature(paths):
    return tuple(
        (str(p), Path(p).stat().st_mtime_ns, Path(p).stat().st_size)
        for p in paths
        if Path(p).exists()
    )


def audited_pool(matrix, metadata, exclusions):
    if not matrix.columns.is_unique or not metadata.index.is_unique:
        raise ValueError("Model identifiers must be unique.")
    if not matrix.columns.isin(metadata.index).all():
        raise ValueError("Each candidate requires model metadata.")
    rejected = matrix.columns.intersection(exclusions["Sample"])
    ids = matrix.columns.difference(rejected, sort=False)
    return matrix[ids], metadata.loc[ids].copy(), len(rejected)


def filter_candidates(
    matrix,
    metadata,
    model_types,
    query_class=None,
    same_class=False,
    schema="cRegMap.k7",
):
    ids = matrix.columns[metadata.loc[matrix.columns, "Model_Type"].isin(model_types)]
    if same_class:
        if query_class is None or pd.isna(query_class) or query_class == "Unknown":
            raise ValueError("Same-class search requires an available query class.")
        ids = ids[metadata.loc[ids, schema].eq(query_class)]
    if not len(ids):
        raise ValueError(
            "No eligible models satisfy these filters. Broaden the filters explicitly."
        )
    return matrix[ids]


def scoring_features(query, models, use_all=True, top_n=None, per_class=False):
    if not query.index.is_unique or not models.index.is_unique:
        raise ValueError("Regulator identifiers must be unique.")
    common = query.index.intersection(models.index)
    if not use_all and top_n is not None:
        if top_n < 1:
            raise ValueError("Top-N must be positive.")
        if per_class:
            chosen = (
                query[query > 0]
                .nlargest(top_n)
                .index.union(query[query < 0].nsmallest(top_n).index)
            )
        else:
            chosen = query.abs().nlargest(top_n).index
        common = common.intersection(chosen)
    if len(common) < 3:
        raise ValueError("At least three measured regulators are required for ranking.")
    p = query.loc[common].to_numpy(dtype=float)
    c = models.loc[common].to_numpy(dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(c).all():
        raise ValueError(
            "Query and candidate profiles must be finite; missing measurements cannot silently become zero."
        )
    if np.ptp(p) <= 1e-12:
        raise ValueError("The query is constant on the selected regulators.")
    good = models.columns[np.ptp(c, axis=0) > 1e-12]
    if not len(good):
        raise ValueError("No informative candidate profiles remain.")
    return common, good


def _selected_regulators(query, models, use_all=True, top_n=None, per_class=False):
    """Match core.compute_ras regulator subsetting without altering core.py."""
    common = query.index.intersection(models.index)
    if not use_all and top_n is not None:
        if per_class:
            top_pos = query[query > 0].sort_values(ascending=False).head(top_n).index
            top_neg = query[query < 0].sort_values(ascending=True).head(top_n).index
            chosen = top_pos.union(top_neg)
        else:
            chosen = query.abs().sort_values(ascending=False).head(top_n).index
        common = common.intersection(chosen)
    return common


def _pearson_matrix(p_vec, c_mat):
    """Vectorized population Pearson correlation between a vector and matrix columns."""
    p_diff = p_vec - np.mean(p_vec)
    c_diff = c_mat - np.mean(c_mat, axis=0)
    norm_p = np.linalg.norm(p_diff)
    norm_c = np.linalg.norm(c_diff, axis=0)
    return (p_diff @ c_diff) / (norm_p * norm_c + 1e-9)


def compute_extended_ras(
    query_vector,
    ref_matrix,
    method="ccc",
    use_all=True,
    top_n=None,
    per_class=False,
    drift_axis=None,
):
    """Compute Regulatory Affinity Scores supporting original and extended research metrics.

    Original methods ('ccc', 'pearson', 'cosine', 'euclidean') delegate verbatim to core.compute_ras.
    Extended methods:
    - 'salience_weighted': Weighted Pearson correlation weighted by |query_vector| driver magnitude.
    - 'spearman': Rank-based Spearman correlation invariant to monotonic platform scaling.
    - 'culture_debiased': Pearson correlation after projecting out the shared in-vitro drift axis.
    """
    if method in {"ccc", "pearson", "cosine", "euclidean"}:
        return compute_ras(
            query_vector,
            ref_matrix,
            method=method,
            use_all=use_all,
            top_n=top_n,
            per_class=per_class,
        )

    common = _selected_regulators(
        query_vector, ref_matrix, use_all=use_all, top_n=top_n, per_class=per_class
    )
    if len(common) < 3:
        raise ValueError("At least three shared regulators are required.")

    p = query_vector.loc[common].to_numpy(dtype=float)
    c = ref_matrix.loc[common].to_numpy(dtype=float)

    if method == "salience_weighted":
        w = np.abs(p)
        w_sum = float(w.sum())
        if w_sum <= 1e-12:
            raise ValueError("Query weights vanish on selected regulators.")
        w_col = w[:, np.newaxis]
        mu_p = float((w * p).sum() / w_sum)
        dp = p - mu_p
        var_p = float((w * (dp ** 2)).sum() / w_sum)
        mu_c = (w_col * c).sum(axis=0, keepdims=True) / w_sum
        dc = c - mu_c
        var_c = (w_col * (dc ** 2)).sum(axis=0) / w_sum
        cov = (w_col * dp[:, np.newaxis] * dc).sum(axis=0) / w_sum
        scores = cov / (np.sqrt(var_p * var_c) + 1e-9)
    elif method == "spearman":
        from scipy.stats import rankdata

        p_rank = rankdata(p, method="average")
        c_rank = np.apply_along_axis(rankdata, 0, c, method="average")
        scores = _pearson_matrix(p_rank, c_rank)
    elif method == "culture_debiased":
        if drift_axis is None:
            if ref_matrix.shape[1] < 5:
                raise ValueError(
                    "culture_debiased requires drift_axis when candidate pool has fewer than 5 models."
                )
            axis_series = ref_matrix.loc[common].mean(axis=1)
        else:
            axis_series = drift_axis.reindex(common)
            if axis_series.isna().any():
                raise ValueError("drift_axis does not cover all scoring regulators.")
        d = axis_series.to_numpy(dtype=float)
        d_norm = float(np.linalg.norm(d))
        if d_norm <= 1e-12:
            raise ValueError("Drift axis has zero norm on selected regulators.")
        u = d / d_norm
        p_perp = p - np.dot(p, u) * u
        c_perp = c - np.outer(u, u @ c)
        scores = _pearson_matrix(p_perp, c_perp)
    else:
        raise ValueError(f"Unknown method '{method}'")

    return pd.Series(scores, index=ref_matrix.columns, name="Affinity_Score")


def recommend_extended_models(
    query_vector,
    ref_matrix,
    top_k=5,
    use_all=True,
    top_n_regs=None,
    per_class=False,
    method="ccc",
    drift_axis=None,
):
    """Rank candidate models using compute_extended_ras while preserving Rank semantics."""
    scores = compute_extended_ras(
        query_vector,
        ref_matrix,
        method=method,
        use_all=use_all,
        top_n=top_n_regs,
        per_class=per_class,
        drift_axis=drift_axis,
    )
    ranked_df = scores.sort_values(ascending=False, kind="stable").to_frame()
    ranked_df["Rank"] = np.arange(1, len(ranked_df) + 1)
    return ranked_df.head(top_k)


def compute_ccc_decomposition(
    query_vector, ref_matrix, use_all=True, top_n=None, per_class=False
):
    """Decompose Lin's CCC into Pattern Correlation (rho) and Scale/Location Fidelity (Cb)."""
    common = _selected_regulators(
        query_vector, ref_matrix, use_all=use_all, top_n=top_n, per_class=per_class
    )
    if len(common) < 3:
        raise ValueError("At least three shared regulators are required.")
    p = query_vector.loc[common].to_numpy(dtype=float)
    c = ref_matrix.loc[common].to_numpy(dtype=float)
    mean_p = float(np.mean(p))
    mean_c = np.mean(c, axis=0)
    var_p = float(np.var(p))
    var_c = np.var(c, axis=0)
    sd_p = float(np.sqrt(var_p))
    sd_c = np.sqrt(var_c)
    cov = np.mean((p - mean_p)[:, np.newaxis] * (c - mean_c), axis=0)
    ccc = (2 * cov) / (var_p + var_c + (mean_p - mean_c) ** 2 + 1e-9)
    rho = cov / (sd_p * sd_c + 1e-9)
    cb = (2 * sd_p * sd_c) / (var_p + var_c + (mean_p - mean_c) ** 2 + 1e-9)
    out = pd.DataFrame(
        {
            "CCC": ccc,
            "Pearson_r": rho,
            "Location_Scale_Cb": cb,
            "SD_Ratio": sd_c / (sd_p + 1e-12),
            "Mean_Shift": mean_c - mean_p,
        },
        index=ref_matrix.columns,
    )
    return out.sort_values("CCC", ascending=False, kind="stable")


def ranking_sensitivity(
    query,
    models,
    method="ccc",
    use_all=True,
    top_n=None,
    per_class=False,
    n_resamples=100,
    seed=42,
    drift_axis=None,
):
    """Feature sensitivity, not calibrated confidence; use exactly the active scoring subset."""
    features, ids = scoring_features(query, models, use_all, top_n, per_class)
    rng = np.random.default_rng(seed)
    wins = pd.Series(0.0, index=ids)
    top5 = wins.copy()
    count = max(3, int(np.ceil(0.8 * len(features))))
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    effective_drift = drift_axis
    if method == "culture_debiased" and effective_drift is None:
        effective_drift = models.loc[features, ids].mean(axis=1)
    for _ in range(n_resamples):
        regs = features[rng.choice(len(features), count, replace=False)]
        scores = compute_extended_ras(
            query.loc[regs],
            models.loc[regs, ids],
            method=method,
            drift_axis=effective_drift,
        ).dropna()
        best = scores.index[np.isclose(scores, scores.max(), atol=1e-12, rtol=0)]
        wins.loc[best] += 1 / len(best)
        cutoff = scores.nlargest(min(5, len(scores))).iloc[-1]
        above = scores.index[scores > cutoff + 1e-12]
        tied = scores.index[np.isclose(scores, cutoff, atol=1e-12, rtol=0)]
        top5.loc[above] += 1
        top5.loc[tied] += (min(5, len(scores)) - len(above)) / len(tied)
    return pd.DataFrame(
        {"Top1_Stability": wins / n_resamples, "Top5_Stability": top5 / n_resamples}
    )


def evidence_table(query, model):
    common = query.index.intersection(model.index)
    table = pd.DataFrame(
        {"Patient_Influence": query.loc[common], "Model_Influence": model.loc[common]}
    )
    table["Absolute_Discrepancy"] = (
        table.Patient_Influence - table.Model_Influence
    ).abs()
    table["Same_Sign"] = np.sign(table.Patient_Influence) == np.sign(
        table.Model_Influence
    )
    table["Conservation_Display_Score"] = (
        table.Patient_Influence.abs() - 2 * table.Absolute_Discrepancy
    )
    return table.sort_values("Absolute_Discrepancy", ascending=False)


def scale_external_influence(influence, stats):
    """Apply the reference-scaling formula, with invalid inputs rejected explicitly."""
    common = influence.index.intersection(stats.index)
    if not len(common):
        raise ValueError("No influence features overlap reference statistics.")
    if not np.isfinite(influence.loc[common].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite influence values returned by projection.")
    sd = stats.loc[common, "std"]
    if (
        not np.isfinite(stats.loc[common, ["mean", "std"]].to_numpy()).all()
        or (sd <= 0).any()
    ):
        raise ValueError("Invalid reference standard deviations.")
    return influence.loc[common].sub(stats.loc[common, "mean"], axis=0).div(sd, axis=0)


def run_projection(base_dir, rscript, grn_path, expression=None, geo_id=None):
    """Preserve the original R projection, with isolated files and no shell interpolation.

    expression is a validated in-memory gene-by-sample matrix. GEO mapping remains
    in the original fetch script. All returned samples are retained for selection.
    """
    base = Path(base_dir).resolve()
    if (expression is None) == (geo_id is None):
        raise ValueError("Supply expression or a GEO accession.")
    if geo_id is not None and not re.fullmatch(r"GS[EM]\d+", geo_id):
        raise ValueError("GEO accession must be GSE or GSM followed by digits.")
    with tempfile.TemporaryDirectory(prefix="regmatch_projection_") as work:
        expr = Path(work) / "expression.csv"
        out = Path(work) / "influence.csv"
        if expression is not None:
            if not expression.index.is_unique or not expression.columns.is_unique:
                raise ValueError("Duplicate gene/sample identifiers.")
            if not np.isfinite(expression.to_numpy(dtype=float)).all():
                raise ValueError("Expression contains nonfinite values.")
            expression.to_csv(expr)
        else:
            fetch = subprocess.run(
                [str(rscript), str(base / "fetch_and_map_geo.R"), geo_id, str(expr)],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if fetch.returncode:
                raise ValueError(f"GEO mapping failed: {fetch.stderr[-4000:]}")
        result = subprocess.run(
            [
                str(rscript),
                str(base / "infer_influence.R"),
                str(grn_path),
                str(expr),
                str(out),
            ],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode:
            raise ValueError(f"R projection failed: {result.stderr[-4000:]}")
        return pd.read_csv(out, index_col=0)


def reference_statistics_for_saved_space(
    raw_patients, saved_normalized, tolerance=1e-8
):
    """Use the scaling convention that reproduces the saved reference atlas.

    consolidation uses np.std(..., ddof=0). Check the saved artifact rather than
    silently introducing a new convention. Gene-expression reference means are
    a different object and cannot be recovered from these influence statistics.
    """
    if not raw_patients.index.equals(
        saved_normalized.index
    ) or not raw_patients.columns.equals(saved_normalized.columns):
        raise ValueError("Raw and normalized atlas identifiers differ.")
    stats = pd.DataFrame(
        {"mean": raw_patients.mean(axis=1), "std": raw_patients.std(axis=1, ddof=0)}
    )
    if not np.isfinite(stats.to_numpy()).all() or stats["std"].le(0).any():
        raise ValueError("Invalid atlas influence reference statistics.")
    reconstructed = scale_external_influence(raw_patients, stats)
    if not np.allclose(
        reconstructed.to_numpy(), saved_normalized.to_numpy(), rtol=0, atol=tolerance
    ):
        raise ValueError(
            "Population reference scaling does not reproduce the saved atlas. Verify its generating code before projecting queries."
        )
    return stats


def restore_published_model_classes(metadata, original_classes):
    """Prefer original nonmissing k7 assignments; never invent Verhaak annotations."""
    result = metadata.copy()
    result["Previous_k7_Label"] = result["cRegMap.k7"]
    result["K7_Label_Source"] = "Existing reference metadata; derivation unverified"
    result["Verhaak_Label_Source"] = (
        "Legacy reference metadata; no independent original model Verhaak annotation supplied"
    )
    ids = result.index.intersection(original_classes.index)
    ids = ids[original_classes.loc[ids, "cRegMap.k7"].notna()]
    result.loc[ids, "cRegMap.k7"] = original_classes.loc[ids, "cRegMap.k7"]
    if "Subtype" in result:
        result.loc[ids, "Subtype"] = original_classes.loc[ids, "cRegMap.k7"]
    result.loc[ids, "K7_Label_Source"] = "Published ccleRMO@classificationInfluence1"
    return result


def prepare_influence_upload(matrix, stats, input_scale):
    """Accept explicitly declared TF influence; never infer activity from expression here.

    Numerical validation cannot certify upstream preprocessing. The caller must
    record/confirm that inputs belong to the published influence representation.
    Unmeasured regulator rows remain absent rather than being replaced by zero.
    """
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError("Duplicate regulator/sample identifiers.")
    common = stats.index.intersection(matrix.index)
    if len(common) < 3 or matrix.shape[1] < 1:
        raise ValueError(
            "At least three reference regulators and one sample are required."
        )
    measured = matrix.loc[common].astype(float)
    if not np.isfinite(measured.to_numpy()).all():
        raise ValueError(
            "Influence measurements must be finite; missing measurements must not be filled with zero."
        )
    if input_scale == "unscaled":
        return scale_external_influence(measured, stats)
    if input_scale == "reference_normalized":
        return measured.copy()
    raise ValueError("Declare unscaled or reference_normalized influence explicitly.")


def nearest_reference_patients(model, patients, patient_metadata, schema="cRegMap.k7", k=15):
    """Return the exact neighbors used for descriptive patient-label votes."""
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Neighbor K must be a positive integer.")
    labels = patient_metadata[schema].reindex(patients.columns).dropna()
    if labels.empty:
        raise ValueError("No labeled reference patients are available.")
    scores = compute_ras(model, patients[labels.index], method="pearson").dropna()
    nearest = scores.sort_values(ascending=False, kind="stable").head(k)
    if nearest.empty:
        raise ValueError("No patient neighbors available for this model.")
    result = nearest.rename("Pearson_Similarity").to_frame()
    result["Patient_Class"] = labels.reindex(result.index)
    result.insert(0, "Neighbor_Rank", range(1, len(result) + 1))
    result.index.name = "Patient"
    return result


def patient_neighborhoods(
    models, patients, patient_metadata, schema="cRegMap.k7", k=15
):
    """Descriptive KNN annotation from reference patients, never stored model labels.

    Neighbors use Pearson similarity over measured high-dimensional influence
    profiles. Votes are unweighted; ties remain Mixed. Fractions are not calibrated
    class probabilities. This function does not modify scores or the candidate pool.
    """
    rows = []
    for model in models:
        nearest = nearest_reference_patients(models[model], patients, patient_metadata, schema, k)
        votes = nearest.Patient_Class.value_counts()
        winners = votes.index[votes.eq(votes.max())]
        row = {
            "Model": model,
            "KNN_Neighborhood": str(winners[0]) if len(winners) == 1 else "Mixed",
            "Neighbor_Support": float(votes.max() / len(nearest)),
            "Reference_Neighbors": len(nearest),
            "Neighbor_Composition": "; ".join(
                f"{label}: {int(count)}/{len(nearest)}"
                for label, count in votes.items()
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def public_model_metadata(metadata):
    """Whitelist model metadata for the UI/exports: no stored class assignments."""
    allowed = [
        "Model_Type",
        "Processing_Regime",
        "Source",
        "Study",
        "Donor",
        "Culture_Condition",
        "Passage",
        "Availability",
        "EGFR_CNA",
    ]
    return metadata[[c for c in allowed if c in metadata]].copy()


def mixed_panel_compatibility_notice(reference_meta, selected_models, ras_metric="ccc"):
    """Return an exploratory compatibility warning when published and reconstructed regimes are mixed."""
    if reference_meta is None or "Model_Type" not in reference_meta.columns:
        return None
    active_types = set(selected_models or []) & set(reference_meta["Model_Type"].dropna().unique())
    has_published = "Cell Line" in active_types
    has_reconstructed = bool(active_types & {"PDX", "Organoid"})
    if not (has_published and has_reconstructed):
        return None
    metric = str(ras_metric).lower()
    if metric == "euclidean":
        extra = (
            " Under Euclidean distance, CCLE's larger L2 norm eliminates 2D cell lines completely "
            "(0% Top-1/Top-5 in the 1,612-patient audit); switch to Pearson or filter by Model Type."
        )
    elif metric in {"ccc", "weighted_cosine"}:
        extra = (
            " Under CCC, this scale asymmetry shifts Top-1 share toward PDX/GBO (10.9% CCLE vs. 29.8% "
            "under scale-invariant Pearson); inspect Pearson (ρ) or filter by Model Type for within-regime rankings."
        )
    else:
        extra = (
            " Scale-invariant metrics reduce the dispersion offset, but absolute cross-panel rank "
            "remains exploratory; filter by Model Type for within-regime rankings."
        )
    return (
        "Exploratory mixed-panel ranking: combining published-space CCLE baselines "
        "(539/539 TFs; median SD 1.80× atlas, median Cb 0.85; GRN inference panel) with reconstructed "
        "RNA-seq PDX/Organoid profiles (505–518/539 measured TFs; median SD 1.07–1.11×, Cb 0.99). "
        "Missing-TF median filling has minimal impact (rank ρ = 0.9993), but cross-panel dispersion "
        "differs systematically." + extra
    )


def load_verified_archetype_extension(base_dir, base_matrix, base_meta):
    """Optionally append provenance-verified Mayo Clinic PDX (N=66) and GSE141945 Organoid (N=11) panels.

    These reconstructed RNA-seq influence profiles are standardized to the saved atlas scale
    and strictly exclude the 614 quarantined historical records.
    """
    lib_dir = Path(base_dir) / "data" / "verified_archetypes"
    mat_path = lib_dir / "verified_pdx_organoid_baselines.csv"
    meta_path = lib_dir / "verified_pdx_organoid_metadata.csv"
    if not mat_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "Verified PDX/Organoid library files not found in data/verified_archetypes/."
        )
    ext_mat = pd.read_csv(mat_path, index_col=0)
    ext_meta = pd.read_csv(meta_path, index_col=0)
    common_tfs = base_matrix.index.intersection(ext_mat.index)
    if len(common_tfs) < len(base_matrix.index):
        raise ValueError("Verified archetype panel does not cover all reference regulators.")
    ext_mat = ext_mat.loc[base_matrix.index]
    new_cols = [c for c in ext_mat.columns if c not in base_matrix.columns]
    merged_mat = pd.concat([base_matrix, ext_mat[new_cols]], axis=1)
    base_m = base_meta.copy()
    ext_m = ext_meta.loc[new_cols].copy()
    if "Source" not in base_m.columns:
        base_m["Source"] = "Audited CCLE baseline (published atlas space)"
    base_m["Processing_Regime"] = "Published atlas space (539/539 TFs; GRN inference panel)"
    regime_map = {
        "PDX": "Reconstructed RNA-seq (505/539 TFs; 34 atlas-median filled)",
        "Organoid": "Reconstructed RNA-seq (518/539 TFs; 21 atlas-median filled)",
    }
    ext_m["Processing_Regime"] = ext_m["Model_Type"].map(regime_map).fillna("Reconstructed RNA-seq")
    merged_meta = pd.concat([base_m, ext_m], axis=0, sort=False)
    counts = ext_m["Model_Type"].value_counts().to_dict()
    return merged_mat, merged_meta, counts


def project_expression_welch(expression, network_path, min_targets=2):
    """Pure-Python Eq. (1) Welch-t influence projection over GBM-CoRegNet signed targets.

    Multi-sample uploads (N >= 2) are cohort gene-centered (reconstructed-space regime);
    single-sample uploads (N == 1) use sample-wise inverse-normal rank standardization
    so expression projection works without requiring an external R/CoRegNet runtime.
    """
    from scipy.special import ndtri
    from scipy.stats import rankdata

    if not isinstance(expression, pd.DataFrame) or expression.empty:
        raise ValueError("Uploaded expression table is empty.")
    expr = expression.apply(pd.to_numeric, errors="coerce")
    expr.index = expr.index.astype(str).str.strip()
    expr.columns = expr.columns.astype(str).str.strip()
    expr = expr.loc[expr.index != ""]
    if expr.index.has_duplicates:
        expr = expr.groupby(level=0).mean()
    expr = expr.dropna(how="all", axis=0).dropna(how="all", axis=1)
    if expr.shape[0] < 100 or expr.shape[1] < 1:
        raise ValueError(
            "Provide a gene-by-sample numeric expression matrix (at least 100 genes and 1 sample)."
        )

    edges = pd.read_csv(network_path)
    if not {"regulator", "target", "sign"}.issubset(edges.columns):
        raise ValueError("Network file must contain regulator, target, and sign columns.")
    edges = edges.drop_duplicates(["regulator", "target", "sign"])

    if expr.shape[1] >= 2:
        mode = "within-cohort gene centering (multi-sample)"
        centered = expr.sub(expr.mean(axis=1), axis=0)
    else:
        mode = "sample-wise inverse-normal rank standardization (single-sample)"
        vals = expr.iloc[:, 0].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        if valid.sum() < 100 or np.ptp(vals[valid]) <= 1e-12:
            raise ValueError("Single-sample expression vector is constant or lacks finite values.")
        ranked = np.full_like(vals, np.nan, dtype=float)
        ranked[valid] = ndtri((rankdata(vals[valid], method="average") - 0.5) / valid.sum())
        centered = pd.DataFrame(ranked, index=expr.index, columns=expr.columns)

    gene_to_idx = {g: i for i, g in enumerate(centered.index)}
    x_mat = centered.to_numpy(dtype=float)
    n_samples = x_mat.shape[1]
    records = {}
    for reg, grp in edges.groupby("regulator", sort=True):
        pos_idx = [gene_to_idx[t] for t in grp.loc[grp["sign"] == 1, "target"] if t in gene_to_idx]
        neg_idx = [gene_to_idx[t] for t in grp.loc[grp["sign"] == -1, "target"] if t in gene_to_idx]
        if len(pos_idx) < min_targets or len(neg_idx) < min_targets:
            continue
        pos = x_mat[pos_idx, :]
        neg = x_mat[neg_idx, :]
        n_pos = np.sum(np.isfinite(pos), axis=0)
        n_neg = np.sum(np.isfinite(neg), axis=0)
        valid_cols = (n_pos >= min_targets) & (n_neg >= min_targets)
        if not np.any(valid_cols):
            continue
        out = np.full(n_samples, np.nan, dtype=float)
        m_pos = np.nanmean(pos[:, valid_cols], axis=0)
        m_neg = np.nanmean(neg[:, valid_cols], axis=0)
        v_pos = np.nanvar(pos[:, valid_cols], axis=0, ddof=1)
        v_neg = np.nanvar(neg[:, valid_cols], axis=0, ddof=1)
        se = np.sqrt(v_pos / n_pos[valid_cols] + v_neg / n_neg[valid_cols])
        t_val = np.divide(m_pos - m_neg, se, out=np.full_like(m_pos, np.nan), where=se > 1e-12)
        out[valid_cols] = t_val
        if np.any(np.isfinite(out)):
            records[reg] = out

    if len(records) < 10:
        raise ValueError(
            f"Only {len(records)} GBM-CoRegNet regulators had >= {min_targets} measured targets per sign. "
            "Check that row identifiers are HGNC gene symbols (e.g., EGFR, SOX2, OLIG2)."
        )
    inf_df = pd.DataFrame.from_dict(records, orient="index", columns=centered.columns)
    inf_df.index.name = "regulator"
    return inf_df, mode


def attach_crispr_specificity(dependency_df, crispr_df, cell_line):
    """Append double-centered Chronos Specificity_Score (Section 3.1) without altering validation.py."""
    if dependency_df is None or dependency_df.empty or "Patient_Master_Regulator" not in dependency_df.columns:
        return dependency_df
    if {"cell_line", "gene_name", "dependency"}.issubset(crispr_df.columns):
        mat = crispr_df.pivot_table(index="gene_name", columns="cell_line", values="dependency")
    else:
        mat = crispr_df.copy()
    if cell_line not in mat.columns:
        return dependency_df
    mat = mat.apply(pd.to_numeric, errors="coerce")
    grand = float(np.nanmean(mat.to_numpy(dtype=float))) if mat.size else 0.0
    spec = mat.sub(mat.mean(axis=1), axis=0).sub(mat.mean(axis=0), axis=1) + grand
    col_spec = spec[cell_line]
    out = dependency_df.copy()
    spec_vals = [
        round(float(col_spec[g]), 4) if (g in col_spec.index and pd.notna(col_spec[g])) else np.nan
        for g in out["Patient_Master_Regulator"]
    ]
    eff_col = f"{cell_line}_CRISPR_Effect"
    insert_at = list(out.columns).index(eff_col) + 1 if eff_col in out.columns else len(out.columns)
    out.insert(insert_at, "Specificity_Score", spec_vals)
    return out
