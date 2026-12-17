from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind
from scientific.scripts.audit_target_support import target_support, infer_from_measured_targets


def test_regulator_expression_is_distinct_from_target_availability():
    expression=pd.DataFrame({'a':[1.,4.,2.,9.], 'b':[3.,2.5,5.,2.],
                             'c':[6.,1.,1.,3.]},index=['act1','act2','rep1','rep2'])
    edges=pd.DataFrame({'regulator':['TF']*4,'target':expression.index,'sign':[1,1,-1,-1]})
    support=target_support(edges,expression.index,['TF'])
    assert support.loc['TF','welch_target_eligible_minTarg1']
    assert not support.loc['TF','installed_coregnet_subset_eligible']
    centered=expression.sub(expression.mean(axis=1),axis=0)
    expected=ttest_ind(centered.iloc[:2].values,centered.iloc[2:].values,equal_var=False,axis=0).statistic
    inferred=infer_from_measured_targets(expression,edges,['TF'])
    np.testing.assert_allclose(inferred.loc['TF'],expected)
    with pytest.raises(ValueError,match='insufficient measured targets'):
        infer_from_measured_targets(expression.iloc[:-1],edges,['TF'])


def test_raw_592_feature_reconstruction_does_not_claim_full_atlas_projection():
    root=Path(__file__).resolve().parents[2]
    result=json.loads((root/'scientific/reports/target_support/summary.json').read_text())
    assert result['raw_features_reconstructed']==592
    assert result['numerically_linked_models']==42
    assert result['max_absolute_error']<1e-10
    assert len(result['target_coverage_insufficient_atlas_features'])==32
    assert set(result['target_eligible_but_regulator_name_absent'])=={'H2AFY2','ZNF788P','ZNF883'}
    assert result['direct_r_output_identity_set_reproduced']
    assert result['NA_linkage_max_absolute_error']<1e-10
    assert result['NA_linkage_next_best_max_error']>1
    assert result['published_patient_projection_status']=='Unresolved'
    assert not result['production_changed']
    assert not result['external_retrieval_run']
