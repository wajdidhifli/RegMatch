from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def test_recovery_inventory_distinguishes_metadata_from_expression():
    report=json.loads((ROOT/'scientific/reports/reconstruction/feasibility.json').read_text())
    assert report['exactly_linked_local_atlas_profiles']==394
    assert report['local_series_value_linked_profiles']==219
    assert report['gill_exact_atlas_links']==59
    assert report['gill_proposed_Human_suffix_links']==16
    assert not report['gill_full_539_coverage']
    assert report['gill_supported_requested_TFs_after_diagnostic_filter']==509
    assert not report['external_test_expression_read']
    assert not report['external_retrieval_run']
    assert not report['production_changed']
    proposed=pd.read_csv(ROOT/'scientific/manifests/reconstruction/gill_candidate_identifier_links.csv')
    assert proposed.expression_column.is_unique
    assert proposed.proposed_atlas_id.is_unique
    assert proposed.status.str.contains('not independently confirmed').all()


def test_corrupt_expression_is_recorded_and_complete_reference_not_adopted():
    quality=json.loads((ROOT/'scientific/reports/reconstruction/gill_input_quality.json').read_text())
    assert sum(len(x['nonnumeric_cells']) for x in quality)==2
    assert all(x['duplicate_symbol_rows']>0 for x in quality)
    config=json.loads((ROOT/'scientific/config/reconstruction_v1.json').read_text())
    assert config['required_primary_features']==539
    assert not config['external_retrieval_allowed']
    assert not config['production_update_allowed']
