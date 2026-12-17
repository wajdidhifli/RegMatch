import importlib.util
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import compute_ras, recommend_cell_lines
from workflow_extensions import (
    filter_candidates,
    audited_pool,
    ranking_sensitivity,
    evidence_table,
    file_signature,
    scoring_features,
    run_projection,
    scale_external_influence,
)

ROOT = Path(__file__).resolve().parents[2]


def data():
    q = pd.Series([1.0, -2.0, 3.0, 4.0, -1.0], index=list("abcde"))
    x = pd.DataFrame({"one": q, "two": -q, "three": q * 0.8})
    m = pd.DataFrame(
        {"Model_Type": ["Cell Line"] * 3, "cRegMap.k7": ["PN", "MES", "PN"]},
        index=x.columns,
    )
    return q, x, m


def test_original_scorer_and_inference_are_unchanged():
    for name in ["core.py", "infer_influence.R", "validation.py"]:
        assert (ROOT / name).read_bytes() == (
            ROOT / "recovery/original_baseline" / name
        ).read_bytes()


def test_original_default_scores_and_rankings_are_preserved():
    q, x, m = data()
    spec = importlib.util.spec_from_file_location(
        "original_core", ROOT / "recovery/original_baseline/core.py"
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    for method in ["ccc", "pearson", "cosine", "euclidean"]:
        pd.testing.assert_frame_equal(
            recommend_cell_lines(q, x, method=method),
            original.recommend_cell_lines(q, x, method=method),
        )


def test_same_class_is_model_filter_not_feature_filter():
    q, x, m = data()
    filtered = filter_candidates(
        x, m, ["Cell Line"], query_class="MES", same_class=True
    )
    assert list(filtered) == ["two"] and filtered.shape[0] == len(q)
    assert recommend_cell_lines(q, filtered).index[0] == "two"


def test_empty_filters_never_fallback():
    q, x, m = data()
    with pytest.raises(ValueError):
        filter_candidates(x, m, [])
    with pytest.raises(ValueError):
        filter_candidates(x, m, ["Cell Line"], query_class="NL", same_class=True)
    with pytest.raises(ValueError):
        filter_candidates(x, m, ["Cell Line"], same_class=True)


def test_provenance_exclusion_is_specific_not_model_type_ban():
    q, x, m = data()
    m.loc["three", "Model_Type"] = "Organoid"
    clean, meta, n = audited_pool(
        x, m, pd.DataFrame({"Sample": ["two"], "Reason": ["Incorrect origin"]})
    )
    assert n == 1 and list(clean) == ["one", "three"]
    assert "Organoid" in meta.Model_Type.values


def test_sensitivity_uses_active_feature_subset_and_is_reproducible():
    q, x, m = data()
    a = ranking_sensitivity(q, x, method="ccc", use_all=False, top_n=4, n_resamples=20)
    pd.testing.assert_frame_equal(
        a,
        ranking_sensitivity(q, x, method="ccc", use_all=False, top_n=4, n_resamples=20),
    )
    assert a.loc["one", "Top1_Stability"] == 1
    features, _ = scoring_features(q, x, use_all=False, top_n=4)
    assert len(features) == 4


def test_missing_or_constant_data_cannot_silently_rank():
    q, x, m = data()
    with pytest.raises(ValueError):
        scoring_features(q * np.nan, x)
    with pytest.raises(ValueError):
        scoring_features(q * 0, x)
    with pytest.raises(ValueError):
        scoring_features(q, x, False, 1)


def test_identical_profile_has_no_discrepancy():
    q, x, m = data()
    e = evidence_table(q, x.one)
    assert e.Absolute_Discrepancy.eq(0).all() and e.Same_Sign.all()


def test_reference_formula_is_unchanged_and_bad_stats_rejected():
    frame = pd.DataFrame({"sample": [3.0, 7.0]}, index=["r1", "r2"])
    stats = pd.DataFrame({"mean": [1.0, 3.0], "std": [2.0, 2.0]}, index=frame.index)
    np.testing.assert_allclose(
        scale_external_influence(frame, stats)["sample"], [1.0, 2.0]
    )
    stats.loc["r1", "std"] = 0
    with pytest.raises(ValueError):
        scale_external_influence(frame, stats)


def test_cache_signature_refreshes_after_export_change(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("old")
    before = file_signature([p])
    p.write_text("new longer")
    assert file_signature([p]) != before


def test_projection_keeps_original_r_arguments_isolates_files_and_retains_all_samples(
    monkeypatch,
):
    calls = []
    paths = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        out = Path(args[-1])
        paths.append(out.parent)
        assert kwargs.get("shell", False) is False
        assert Path(args[1]).name == "infer_influence.R"
        pd.DataFrame(
            {"first": [1.0, 2.0, 3.0], "second": [2.0, 3.0, 4.0]},
            index=["r1", "r2", "r3"],
        ).to_csv(out)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    expression = pd.DataFrame({"s": [1.0, 2.0, 3.0]}, index=["g1", "g2", "g3"])
    for _ in range(2):
        result = run_projection(
            ROOT, "Rscript", ROOT / "network with spaces.rda", expression=expression
        )
        assert list(result) == ["first", "second"]
    assert paths[0] != paths[1] and all(not p.exists() for p in paths)
    assert all(c[0][2] == str(ROOT / "network with spaces.rda") for c in calls)


def test_geo_rejects_shell_input_before_running(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not execute")

    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="accession"):
        run_projection(ROOT, "Rscript", "network", geo_id="GSE1; echo unsafe")


def test_named_regulator_index_does_not_break_original_gap_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visualization import plot_regulatory_gap_bar

    q, x, m = data()
    q.index.name = "Gene"
    fig = plot_regulatory_gap_bar(q, x.one, top_n_regs=3)
    assert len(fig.axes) == 2
    plt.close(fig)


def test_saved_atlas_normalization_contract_uses_population_sd():
    from workflow_extensions import reference_statistics_for_saved_space

    raw = pd.DataFrame(
        {"a": [1.0, 2.0], "b": [3.0, 6.0], "c": [6.0, 7.0]}, index=["r1", "r2"]
    )
    population = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1, ddof=0), axis=0)
    stats = reference_statistics_for_saved_space(raw, population)
    np.testing.assert_allclose(scale_external_influence(raw, stats), population)
    sample = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1, ddof=1), axis=0)
    with pytest.raises(ValueError, match="does not reproduce"):
        reference_statistics_for_saved_space(raw, sample)


def test_original_model_classes_override_predictions_without_inventing_verhaak():
    from workflow_extensions import restore_published_model_classes

    _, _, meta = data()
    meta["Subtype"] = meta["cRegMap.k7"]
    meta["Verhaak"] = ["Neural", "Classical", "Proneural"]
    original = pd.DataFrame({"cRegMap.k7": ["MES"], "Verhaak": [np.nan]}, index=["one"])
    result = restore_published_model_classes(meta, original)
    assert result.loc["one", "cRegMap.k7"] == "MES"
    assert result.loc["one", "Subtype"] == "MES"
    assert result.loc["one", "Previous_k7_Label"] == "PN"
    assert result.loc["one", "Verhaak"] == "Neural"  # Not fabricated from k7.
    assert (
        result.loc["one", "K7_Label_Source"]
        == "Published ccleRMO@classificationInfluence1"
    )
    assert result.loc["two", "cRegMap.k7"] == meta.loc["two", "cRegMap.k7"]


def test_real_reference_files_and_class_export_contract():
    from workflow_extensions import (
        reference_statistics_for_saved_space,
        restore_published_model_classes,
    )

    raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    saved = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    stats = reference_statistics_for_saved_space(raw, saved)
    assert np.allclose(stats["std"], raw.std(axis=1, ddof=0))
    original = pd.read_csv(
        ROOT / "data/quality/original_model_class_export.csv", index_col=0
    )
    meta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0).loc[original.index]
    updated = restore_published_model_classes(meta, original)
    pd.testing.assert_series_equal(updated["cRegMap.k7"], original["cRegMap.k7"])
    assert (meta["cRegMap.k7"] != updated["cRegMap.k7"]).sum() == 8


def test_precomputed_influence_scaling_is_explicit_and_not_applied_twice():
    from workflow_extensions import prepare_influence_upload

    raw = pd.DataFrame({"sample": [3.0, 7.0, -2.0]}, index=["r1", "r2", "r3"])
    stats = pd.DataFrame(
        {"mean": [1.0, 3.0, 0.0], "std": [2.0, 2.0, 1.0]}, index=raw.index
    )
    scaled = prepare_influence_upload(raw, stats, "unscaled")
    np.testing.assert_allclose(scaled["sample"], [1.0, 2.0, -2.0])
    pd.testing.assert_frame_equal(
        prepare_influence_upload(scaled, stats, "reference_normalized"), scaled
    )
    with pytest.raises(ValueError, match="Declare"):
        prepare_influence_upload(raw, stats, "guess")


def test_precomputed_influence_missing_rows_are_not_fabricated():
    from workflow_extensions import prepare_influence_upload

    raw = pd.DataFrame({"sample": [1.0, 2.0, 3.0]}, index=["r1", "r2", "r3"])
    stats = pd.DataFrame(
        {"mean": [0.0] * 4, "std": [1.0] * 4}, index=["r1", "r2", "r3", "unmeasured"]
    )
    result = prepare_influence_upload(raw, stats, "unscaled")
    assert list(result.index) == ["r1", "r2", "r3"]
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_influence_upload(pd.concat([raw, raw]), stats, "unscaled")


def test_real_precomputed_sample_reproduces_original_atlas_ranking():
    from workflow_extensions import (
        prepare_influence_upload,
        reference_statistics_for_saved_space,
    )

    raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    normalized = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    models = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0).iloc[
        :, :42
    ]
    stats = reference_statistics_for_saved_space(raw, normalized)
    sample = raw.columns[0]
    supplied = prepare_influence_upload(raw[[sample]], stats, "unscaled")
    np.testing.assert_allclose(
        supplied[sample], normalized[sample], rtol=1e-12, atol=1e-12
    )
    actual = recommend_cell_lines(supplied[sample], models)
    expected = recommend_cell_lines(normalized[sample], models)
    assert list(actual.index) == list(expected.index)
    np.testing.assert_allclose(
        actual.Affinity_Score, expected.Affinity_Score, atol=1e-12
    )
