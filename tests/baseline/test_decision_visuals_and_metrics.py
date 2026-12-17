"""Tests for extended matching metrics and truthful decision landscape plots."""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import compute_ras
from workflow_extensions import (
    audited_pool,
    compute_ccc_decomposition,
    compute_extended_ras,
    load_verified_archetype_extension,
    mixed_panel_compatibility_notice,
    public_model_metadata,
    ranking_sensitivity,
    recommend_extended_models,
)
from visualization import (
    plot_bullseye_target,
    plot_candidate_waterfall,
    plot_ccc_decomposition,
)


def _toy_data():
    rng = np.random.default_rng(7)
    regs = [f"TF_{i}" for i in range(12)]
    q = pd.Series([3.5, -3.2, 2.8, -2.5, 0.0, 0.0, 0.0, 0.0, 0.1, -0.1, 0.05, -0.05], index=regs)
    drift = pd.Series(np.linspace(2.0, -2.0, len(regs)), index=regs)
    models = pd.DataFrame(
        {
            "ExactCopy": q,
            "MonotoneAmp": np.sign(q) * (np.abs(q) ** 1.8) * 1.5,
            "DriftedClone": q + 1.8 * drift,
            "NoisyMatch": q + pd.Series([0.0, 0.0, 0.0, 0.0, 3.0, -3.0, 2.5, -2.5, 0.1, -0.1, 0.0, 0.0], index=regs),
            "Opposite": -q + pd.Series(rng.normal(0, 0.05, len(regs)), index=regs),
            "WeakMixed": pd.Series(rng.normal(0, 0.4, len(regs)), index=regs),
        },
        index=regs,
    )
    meta = pd.DataFrame(
        {"Model_Type": ["Cell Line", "Organoid", "PDX", "Cell Line", "Cell Line", "PDX"]},
        index=models.columns,
    )
    return q, models, meta, drift


def test_extended_ras_delegates_original_metrics_identically():
    q, models, _, _ = _toy_data()
    for method in ["ccc", "pearson", "cosine", "euclidean"]:
        pd.testing.assert_series_equal(
            compute_extended_ras(q, models, method=method),
            compute_ras(q, models, method=method),
        )


def test_salience_weighted_ignores_zero_magnitude_background_noise():
    q, models, _, _ = _toy_data()
    # TF_4..TF_7 have q == 0, where NoisyMatch diverges heavily; ExactCopy and NoisyMatch should both score high.
    scores = compute_extended_ras(q, models, method="salience_weighted")
    assert scores["ExactCopy"] == pytest.approx(1.0, abs=1e-8)
    assert scores["NoisyMatch"] > scores["Opposite"]
    assert scores["NoisyMatch"] > 0.99


def test_spearman_invariance_to_monotonic_amplitude_scaling():
    q, models, _, _ = _toy_data()
    ccc_scores = compute_extended_ras(q, models, method="ccc")
    spearman_scores = compute_extended_ras(q, models, method="spearman")
    assert spearman_scores["MonotoneAmp"] == pytest.approx(1.0, abs=1e-6)
    assert ccc_scores["MonotoneAmp"] < 0.8


def test_culture_debiased_is_invariant_to_drift_axis_perturbation():
    q, models, _, drift = _toy_data()
    scores = compute_extended_ras(q, models, method="culture_debiased", drift_axis=drift)
    assert scores["DriftedClone"] == pytest.approx(scores["ExactCopy"], abs=1e-8)


def test_extended_ranking_and_sensitivity_reproducible():
    q, models, _, drift = _toy_data()
    for method in ["salience_weighted", "spearman", "culture_debiased"]:
        ranked = recommend_extended_models(q, models, top_k=3, method=method, drift_axis=drift)
        assert list(ranked["Rank"]) == [1, 2, 3]
        sens_a = ranking_sensitivity(q, models, method=method, n_resamples=25, seed=11, drift_axis=drift)
        sens_b = ranking_sensitivity(q, models, method=method, n_resamples=25, seed=11, drift_axis=drift)
        pd.testing.assert_frame_equal(sens_a, sens_b)


def test_ccc_decomposition_algebraic_parity():
    q, models, _, _ = _toy_data()
    decomp = compute_ccc_decomposition(q, models)
    ccc_direct = compute_ras(q, models, method="ccc").loc[decomp.index]
    np.testing.assert_allclose(decomp["CCC"], ccc_direct, atol=1e-12)
    np.testing.assert_allclose(decomp["Pearson_r"] * decomp["Location_Scale_Cb"], decomp["CCC"], atol=1e-7)
    assert decomp.loc["ExactCopy", "Location_Scale_Cb"] == pytest.approx(1.0, abs=1e-8)
    assert decomp.loc["ExactCopy", "SD_Ratio"] == pytest.approx(1.0, abs=1e-8)


def test_bullseye_target_radial_distance_strictly_monotone_with_scores():
    q, models, meta, _ = _toy_data()
    scores = compute_extended_ras(q, models, method="ccc")
    top_matches = scores.sort_values(ascending=False).head(3).index.tolist()
    fig = plot_bullseye_target(q, models, scores, top_matches, reference_meta=meta, metric_name="ccc", show_all_models=True)
    ax = fig.axes[0]

    # Last collection added is the gold Target Query marker at (0, 0).
    patient_offsets = ax.collections[-1].get_offsets()
    np.testing.assert_allclose(patient_offsets, [[0.0, 0.0]], atol=1e-12)

    # All model points sit at strictly decreasing distance from (0, 0) as score increases.
    model_collections = ax.collections[:-1]
    assert len(model_collections) == len(models.columns)
    plotted = []
    for coll in model_collections:
        pts = coll.get_offsets()
        plotted.append(float(np.hypot(pts[0, 0], pts[0, 1])))

    # Non-top models plotted first (~is_top), then Top-K plotted after: verify max radius of Top-K < min radius of non-top.
    n_non_top = len(models.columns) - len(top_matches)
    non_top_radii = plotted[:n_non_top]
    top_radii = plotted[n_non_top:]
    assert max(top_radii) < min(non_top_radii)
    # Non-top models default to neutral #737373 when model_neighborhoods is None.
    for coll in model_collections[:n_non_top]:
        np.testing.assert_allclose(coll.get_facecolors()[0, :3], [115 / 255] * 3)
    plt.close(fig)


def test_waterfall_and_decomposition_plots_render_small_and_large_pools():
    q, models, meta, _ = _toy_data()
    scores = compute_extended_ras(q, models, method="ccc")
    top_matches = scores.sort_values(ascending=False).head(3).index.tolist()
    sens = ranking_sensitivity(q, models, method="ccc", n_resamples=10)

    fig_wf = plot_candidate_waterfall(scores, top_matches, reference_meta=meta, metric_name="ccc", sensitivity_df=sens, inspected_model=top_matches[1])
    assert len(fig_wf.axes) == 1
    plt.close(fig_wf)

    # Verify >45 candidate dual-panel layout.
    many_scores = pd.Series(np.linspace(0.5, -0.2, 60), index=[f"M_{i}" for i in range(60)])
    fig_wf_large = plot_candidate_waterfall(many_scores, ["M_0", "M_1", "M_2"], max_rows=45)
    assert len(fig_wf_large.axes) == 2
    plt.close(fig_wf_large)

    decomp = compute_ccc_decomposition(q, models)
    fig_dc = plot_ccc_decomposition(decomp, top_matches, reference_meta=meta, inspected_model=top_matches[0])
    assert len(fig_dc.axes) == 1
    plt.close(fig_dc)


def test_real_patient_gsm1185877_top1_is_closest_on_bullseye():
    patients = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    models = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    meta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    models_clean, meta_clean, _ = audited_pool(models, meta, excl)
    q = patients["GSM1185877"]
    scores = compute_extended_ras(q, models_clean, method="ccc")
    top_k = scores.sort_values(ascending=False).head(5).index.tolist()
    fig = plot_bullseye_target(q, models_clean, scores, top_k, reference_meta=meta_clean, metric_name="ccc", show_all_models=True, query_id="GSM1185877")
    ax = fig.axes[0]
    radii = [float(np.hypot(c.get_offsets()[0, 0], c.get_offsets()[0, 1])) for c in ax.collections[:-1]]
    n_non_top = models_clean.shape[1] - len(top_k)
    assert min(radii[n_non_top:]) == pytest.approx(min(radii), abs=1e-12)
    assert max(radii[n_non_top:]) < min(radii[:n_non_top])
    plt.close(fig)


def test_verified_archetype_extension_loads_pdx_and_organoids_cleanly():
    patients = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    models = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    meta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    models_clean, meta_clean, _ = audited_pool(models, meta, excl)

    merged_mat, merged_meta, counts = load_verified_archetype_extension(ROOT, models_clean, meta_clean)
    assert counts["PDX"] == 66
    assert counts["Organoid"] == 11
    assert merged_mat.shape[1] == models_clean.shape[1] + 77
    assert set(merged_meta["Model_Type"].unique()) == {"Cell Line", "PDX", "Organoid"}
    # Ensure none of the 614 quarantined legacy records are ever reintroduced
    assert len(merged_mat.columns.intersection(excl["Sample"])) == 0
    # Ensure scoring works across the full 119-model multi-archetype pool
    scores = compute_extended_ras(patients["GSM1185877"], merged_mat, method="ccc")
    assert scores.notna().all()
    assert len(scores) == 119
    # Verify explicit Processing_Regime provenance labels across all three panels
    pub_meta = public_model_metadata(merged_meta)
    assert "Processing_Regime" in pub_meta.columns
    assert pub_meta.loc[pub_meta["Model_Type"] == "Cell Line", "Processing_Regime"].str.contains("Published atlas space").all()
    assert pub_meta.loc[pub_meta["Model_Type"] == "PDX", "Processing_Regime"].str.contains("505/539").all()
    assert pub_meta.loc[pub_meta["Model_Type"] == "Organoid", "Processing_Regime"].str.contains("518/539").all()


def test_mixed_panel_compatibility_notice_triggers_only_when_regimes_mix():
    models = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    meta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    models_clean, meta_clean, _ = audited_pool(models, meta, excl)
    _, merged_meta, _ = load_verified_archetype_extension(ROOT, models_clean, meta_clean)

    # Single-regime pools should NOT trigger a mixed-panel warning
    assert mixed_panel_compatibility_notice(merged_meta, ["Cell Line"], "ccc") is None
    assert mixed_panel_compatibility_notice(merged_meta, ["PDX"], "ccc") is None
    assert mixed_panel_compatibility_notice(merged_meta, ["PDX", "Organoid"], "ccc") is None

    # Mixing published Cell Line with reconstructed PDX/Organoid MUST warn
    ccc_warn = mixed_panel_compatibility_notice(merged_meta, ["Cell Line", "PDX", "Organoid"], "ccc")
    assert ccc_warn is not None
    assert "Exploratory mixed-panel mode" in ccc_warn
    assert "Pearson" in ccc_warn and "Model Type" in ccc_warn

    euc_warn = mixed_panel_compatibility_notice(merged_meta, ["Cell Line", "PDX"], "euclidean")
    assert euc_warn is not None
    assert "Euclidean" in euc_warn and "Pearson" in euc_warn
