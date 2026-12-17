from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from core import compute_ras
from scientific.metrics import (paired_profile_metrics, score_matrix, validate_matrix,
                                assert_donor_disjoint, require_compatible, ranking_agreement)

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    return pd.DataFrame({"a": [1., 2., -1., 4.], "b": [2., -1., 3., 1.]}, index=list('wxyz'))


def test_high_pearson_does_not_establish_compatibility():
    x = fixture()
    metrics = paired_profile_metrics(x, x * 3 + 10)
    np.testing.assert_allclose(metrics.pearson, 1)
    assert (metrics.ccc < 0.2).all()
    assert (metrics.relative_l2_error > 1).all()
    assert (metrics.location_scale_agreement < 0.2).all()


def test_feature_order_is_aligned_and_partial_features_fail_closed():
    x = fixture()
    np.testing.assert_allclose(paired_profile_metrics(x, x.iloc[::-1, ::-1]).ccc, 1)
    with pytest.raises(ValueError, match="Feature identities"):
        paired_profile_metrics(x, x.iloc[:-1])
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_matrix(x * np.nan)
    with pytest.raises(ValueError, match="duplicated"):
        validate_matrix(pd.concat([x, x]))


@pytest.mark.parametrize('metric', ['ccc', 'pearson'])
def test_audit_score_matches_unchanged_production_score(metric):
    x = fixture()
    gallery = pd.DataFrame({'g1': x.a * 2, 'g2': -x.b, 'g3': x.a + 3})
    audit = score_matrix(x, gallery, metric)
    for query in x:
        np.testing.assert_allclose(audit.loc[query], compute_ras(x[query], gallery, method=metric), atol=1e-14)


def test_ccc_decomposition_and_standardization_equivalence():
    x = fixture()
    y = x * 2 + 1
    m = paired_profile_metrics(x, y)
    np.testing.assert_allclose(m.ccc, m.pearson * m.location_scale_agreement)
    zx = x.sub(x.mean(), axis=1).div(x.std(ddof=0), axis=1)
    zy = y.sub(y.mean(), axis=1).div(y.std(ddof=0), axis=1)
    np.testing.assert_allclose(paired_profile_metrics(zx, zy).ccc, paired_profile_metrics(zx, zy).pearson, atol=1e-14)


def test_donor_split_and_representation_guards():
    assert_donor_disjoint(['study:1'], ['study:2'])
    with pytest.raises(ValueError, match="Donor leakage"):
        assert_donor_disjoint(['study:1'], ['study:1'])
    with pytest.raises(ValueError):
        assert_donor_disjoint([], ['study:1'])
    for status in ['Unresolved', 'Reconstructed-space method']:
        with pytest.raises(ValueError, match="demonstrated compatibility"):
            require_compatible(status, ['TF1'], ['TF1'])
    with pytest.raises(ValueError, match="Complete measured"):
        require_compatible('Published-space compatible', ['TF1'], ['TF1', 'TF2'])


def test_ranking_comparison_requires_identical_gallery():
    x = pd.DataFrame({'g1': [0.7], 'g2': [0.2]}, index=['query'])
    assert ranking_agreement(x, x).top1_preserved.all()
    with pytest.raises(ValueError, match="identical queries and galleries"):
        ranking_agreement(x, x[['g1']])


def test_manifest_groups_regions_and_marks_missing_development_profiles():
    samples = pd.read_csv(ROOT/'scientific/manifests/paired_samples.csv')
    donors = pd.read_csv(ROOT/'scientific/manifests/paired_donors.csv')
    development = samples[samples.study.eq('GSE141945')]
    assert len(development) == 85
    assert development.expression_available.sum() == 81
    assert development[development.expression_available].donor.nunique() == 12
    assert development[development.donor_local_id.eq(7788)].donor.nunique() == 1
    assert development[development.donor_local_id.eq(7884)].donor.nunique() == 1
    assert donors.loc[donors.donor.eq('GSE141945:7788'), 'query_candidate'].iloc[0] == '7788ANT_Tumor'
    assert donors.loc[donors.donor.eq('GSE141945:8010'), 'organoid_candidate'].isna().all()
    config = json.loads((ROOT/'scientific/config/benchmark_v1.json').read_text())
    assert config['external_evaluation_authorized_by_lock'] is False
    assert config['final_preprocessing'] is None


def test_no_silent_539_feature_compatibility_claim():
    features = pd.read_csv(ROOT/'scientific/manifests/features_539.csv')
    assert len(features) == 539 and features.regulator.is_unique
    assert features.legacy_model_imputed.sum() == 32
    summary = json.loads((ROOT/'scientific/reports/g1/audit_summary.json').read_text())
    assert summary['representation_status'] == 'Unresolved'
    assert not summary['external_retrieval_executed']
    assert summary['centered_ccle_reproduction']['compared_samples'] == 41
    assert summary['centered_ccle_reproduction']['max_absolute_error'] < 1e-10
