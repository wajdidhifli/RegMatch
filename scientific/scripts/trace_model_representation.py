"""Point 1 diagnostics: explain what the raw/joint discrepancy is and is not.

No representation is chosen or modified, and no external retrieval is run.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scientific.metrics import sha256, validate_matrix

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'scientific/reports/point1_model_representation'


def representation_diagnostics(raw, joint):
    validate_matrix(raw)
    validate_matrix(joint)
    raw_all = raw
    features = joint.index.intersection(raw.index, sort=False)
    raw = raw.loc[features, joint.columns]
    x, y = raw.to_numpy(), joint.loc[features].to_numpy()
    # Test affine row/column transformations as explanations, not as corrections.
    def affine_residual(x, y, axis):
        dx, dy = x-x.mean(axis=axis, keepdims=True), y-y.mean(axis=axis, keepdims=True)
        slope = (dx*dy).sum(axis=axis, keepdims=True)/(dx*dx).sum(axis=axis, keepdims=True)
        fitted = y.mean(axis=axis, keepdims=True)+slope*dx
        return float(np.abs(y-fitted).max())
    # A feature permutation would preserve a row vector exactly across all models.
    return {
        'shared_features': len(features), 'models': len(joint.columns),
        'exact_matching_cells_fraction_at_1e_minus_12': float(np.isclose(x,y,rtol=1e-12,atol=1e-12).mean()),
        'per_feature_affine_max_residual': affine_residual(x,y,1),
        'per_model_affine_max_residual': affine_residual(x,y,0),
        'joint_rows_matching_any_raw_row_at_1e_minus_8': int((cdist(joint.to_numpy(),raw_all.loc[:,joint.columns].to_numpy()).min(axis=1)<1e-8).sum()),
        'median_per_model_spearman': float(raw.corrwith(joint.loc[features],method='spearman').median()),
        'joint_missing_from_raw_features': joint.index.difference(raw.index).tolist(),
    }


def main():
    raw_path = ROOT/'scientific/reports/g1/r_assets/ccle_raw_influence.csv'
    joint_path = OUT/'stored_joint_model_data.csv'
    raw = pd.read_csv(raw_path,index_col=0)
    joint = pd.read_csv(joint_path,index_col=0)
    result = representation_diagnostics(raw,joint)
    slots = pd.read_csv(OUT/'source_slot_checks.csv').set_index('check').max_absolute_error
    result['source_slot_checks'] = slots.to_dict()
    missing = joint.loc[result['joint_missing_from_raw_features']]
    result['additional_32_joint_rows_sd_min'] = float(missing.std(axis=1,ddof=0).min())
    result['additional_32_joint_rows_sd_max'] = float(missing.std(axis=1,ddof=0).max())
    result['conclusion'] = 'Nontrivial source-representation difference; generating transformation remains unresolved'
    result['not_explained_by'] = ['Selecting scale.data instead of data', 'Simple per-feature affine scaling',
                                'Simple per-model affine scaling', 'Simple feature-row reordering']
    result['not_ruled_out'] = ['Upstream activity inference differences', 'Target-gene universe differences',
                              'Earlier network/version differences', 'Undocumented transformation or imputation before stored joint values']
    result['required_evidence'] = 'Code and intermediate files assembling the 539x1654 Seurat input; do not infer provenance from numeric similarity alone'
    result['production_changed'] = False
    result['external_retrieval_run'] = False
    sources = [raw_path,joint_path,OUT/'source_slot_checks.csv',
               ROOT/'scientific/scripts/trace_model_representation.R',Path(__file__)]
    result['sha256'] = {str(p.relative_to(ROOT)):sha256(p) for p in sources}
    (OUT/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
