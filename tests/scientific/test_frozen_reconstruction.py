import numpy as np
import pandas as pd
import pytest
from scientific.reconstruction.frozen import fit_reference, fit_activity_scale, project_query


def inputs():
    rng=np.random.default_rng(171)
    x=pd.DataFrame(rng.normal(5,1,(8,6)),index=[f'g{i}' for i in range(8)],columns=[f's{i}' for i in range(6)])
    edges=pd.DataFrame({'regulator':['TF1']*6+['TF2']*6,
        'target':['g0','g1','g2','g3','g4','g5','g1','g2','g3','g5','g6','g7'],
        'sign':[1,1,1,-1,-1,-1]*2})
    options={'units':'log2_FPKM_plus1','domain':'documented_FPKM_pipeline_v1',
        'sample_donors':{c:'donor_'+c for c in x},'expression_hash':'fixture_expression',
        'network_hash':'fixture_network'}
    return x,edges,options


def test_single_and_batch_projection_are_invariant_and_reference_is_frozen():
    x,e,opts=inputs()
    ref=fit_reference(x,e,['TF1','TF2'],**opts)
    before=ref.manifest()
    q=x[['s0']].rename(columns={'s0':'query'})+0.4
    batch=pd.concat([q,x[['s1']].rename(columns={'s1':'other'})*1.8],axis=1)
    alone=ref.transform(q,units=ref.units,domain=ref.domain,evaluation_donors=['heldout'])
    together=ref.transform(batch,units=ref.units,domain=ref.domain,evaluation_donors=['heldout','other'])
    np.testing.assert_allclose(alone['query'],together['query'],rtol=0,atol=1e-13)
    assert before==ref.manifest()
    scaler=fit_activity_scale(ref,x)
    scaled=scaler.transform(alone)
    np.testing.assert_allclose(scaled['query'],scaler.transform(together)['query'],atol=1e-13)
    assert scaler.gene_reference_sha256==ref.manifest()['configuration_sha256']
    np.testing.assert_allclose(project_query(ref,scaler,q,units=ref.units,domain=ref.domain),scaled)
    another=fit_reference(x+1,e,['TF1','TF2'],**opts)
    with pytest.raises(ValueError,match='configurations do not match'):
        project_query(another,scaler,q,units=ref.units,domain=ref.domain)


def test_missing_targets_units_domains_and_donor_leakage_fail_closed():
    x,e,opts=inputs()
    ref=fit_reference(x,e,['TF1','TF2'],**opts)
    with pytest.raises(ValueError,match='Missing 1 frozen target'):
        ref.transform(x.drop(index='g0'),units=ref.units,domain=ref.domain)
    with pytest.raises(ValueError,match='units/reference domain mismatch'):
        ref.transform(x,units='log2_TPM_plus1',domain=ref.domain)
    with pytest.raises(ValueError,match='units/reference domain mismatch'):
        ref.transform(x,units=ref.units,domain='another_platform')
    with pytest.raises(ValueError,match='Donor leakage'):
        ref.transform(x,units=ref.units,domain=ref.domain,evaluation_donors=['donor_s0'])
    with pytest.raises(ValueError,match='exactly the recorded training'):
        fit_activity_scale(ref,x+1)


def test_complete_features_are_required_unless_partial_diagnostic_is_explicit():
    x,e,opts=inputs()
    with pytest.raises(ValueError,match='insufficient measured targets'):
        fit_reference(x,e,['TF1','TF2','unmeasured'],**opts)
    ref=fit_reference(x,e,['TF1','TF2','unmeasured'],allow_partial=True,**opts)
    assert not ref.manifest()['complete_requested_feature_contract']
    assert ref.manifest()['requested_features']==['TF1','TF2','unmeasured']
    assert ref.manifest()['fitted_features']==['TF1','TF2']
    scaler=fit_activity_scale(ref,x)
    with pytest.raises(ValueError,match='Incomplete requested feature contract'):
        project_query(ref,scaler,x,units=ref.units,domain=ref.domain)


def test_donors_and_declared_normalized_units_are_required():
    x,e,opts=inputs()
    opts['sample_donors']={}
    with pytest.raises(ValueError,match='Every training sample'):
        fit_reference(x,e,['TF1'],**opts)
    _,_,opts=inputs()
    opts['units']='raw_counts'
    with pytest.raises(ValueError,match='normalized-expression unit'):
        fit_reference(x,e,['TF1'],**opts)
