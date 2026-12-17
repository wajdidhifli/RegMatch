from pathlib import Path
import json
import numpy as np
import pandas as pd
from scientific.scripts.trace_model_representation import representation_diagnostics


def test_diagnostics_distinguish_affine_changes_and_row_permutation():
    raw = pd.DataFrame([[1.,4.,2.,7.],[3.,2.,6.,1.],[8.,1.,3.,4.]],index=['a','b','c'])
    adjusted = raw.mul(pd.Series([2.,3.,4.],index=raw.index),axis=0).add(5)
    result = representation_diagnostics(raw,adjusted)
    assert result['per_feature_affine_max_residual'] < 1e-12
    assert result['per_model_affine_max_residual'] > 0.1
    reordered_values = raw.copy()
    reordered_values.iloc[:] = raw.iloc[::-1].values
    result = representation_diagnostics(raw,reordered_values)
    assert result['joint_rows_matching_any_raw_row_at_1e_minus_8'] == 3


def test_actual_discrepancy_is_in_source_data_not_only_scaled_slot():
    root=Path(__file__).resolve().parents[2]
    result=json.loads((root/'scientific/reports/point1_model_representation/diagnostics.json').read_text())
    slots=result['source_slot_checks']
    assert slots['joint_counts_vs_data_all_samples'] == 0
    assert slots['joint_data_patients_vs_patient_influence'] == 0
    assert slots['joint_counts_vs_raw_models_shared_rows'] > 30
    assert result['per_feature_affine_max_residual'] > 1
    assert result['per_model_affine_max_residual'] > 1
    assert result['joint_rows_matching_any_raw_row_at_1e_minus_8'] == 0
    assert len(result['joint_missing_from_raw_features']) == 32
    assert result['additional_32_joint_rows_sd_min'] > 0
    assert not result['production_changed']
    assert not result['external_retrieval_run']
