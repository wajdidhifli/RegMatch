from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scientific.reconstruction.latnet import fit_prediction,median_fallback

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/published_pipeline'


def fitted():
    reference=pd.read_csv(OUT/'latnet_fixture_reference.csv',index_col=0)
    query=pd.read_csv(OUT/'latnet_fixture_query.csv',index_col=0)
    program={'Target':'Y','coact':'A B','corep':'R'}
    options={'donors':{c:c for c in reference},'domain':'synthetic_verification','reference_sha256':'fixture'}
    return fit_prediction(program,reference,**options),reference,query,program,options


def test_prediction_matches_original_R_and_is_single_sample_invariant():
    model,reference,query,program,options=fitted()
    expected=pd.read_csv(OUT/'latnet_original_predictions.csv').set_index('sample').prediction
    state=model.manifest()
    actual=model.predict(query,domain=model.domain,evaluation_donors=list(query))
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    one=model.predict(query.iloc[:,[0]],domain=model.domain,evaluation_donors=[query.columns[0]])
    np.testing.assert_allclose(one.iloc[0],actual.iloc[0],atol=1e-12)
    assert state==model.manifest()


def test_missing_responses_predictors_and_leakage_are_not_filled_with_fake_values():
    model,reference,query,program,options=fitted()
    with pytest.raises(ValueError,match='Response gene is absent'):
        fit_prediction(program,reference.drop(index='Y'),**options)
    with pytest.raises(ValueError,match='Missing required measured predictor'):
        model.predict(query.drop(index='A'),domain=model.domain)
    with pytest.raises(ValueError,match='domain mismatch'):
        model.predict(query,domain='unvalidated_patient_platform')
    with pytest.raises(ValueError,match='Donor leakage'):
        model.predict(query,domain=model.domain,evaluation_donors=[reference.columns[0]])


def test_frozen_median_fallback_is_not_mean_or_standardized_zero():
    train=pd.DataFrame({'p1':[0.,2.],'p2':[1.,3.],'p3':[20.,4.]},index=['TF1','TF2'])
    query=pd.DataFrame({'q':[np.nan,0.]},index=train.index)
    filled,mask,median=median_fallback(query,train,training_donors=list(train),evaluation_donors=['q'])
    assert filled.loc['TF1','q']==1.
    assert mask.loc['TF1','q'] and not mask.loc['TF2','q']
    assert filled.loc['TF2','q']==0.
    z=(filled['q']-train.mean(axis=1))/train.std(axis=1,ddof=0)
    assert z.loc['TF1']!=0.
    with pytest.raises(ValueError,match='Donor leakage'):
        median_fallback(query,train,training_donors=list(train),evaluation_donors=['p1'])
    with pytest.raises(ValueError,match='No training median'):
        median_fallback(query,train.assign(p1=np.nan,p2=np.nan,p3=np.nan),training_donors=list(train))


def test_published_stage_audit_does_not_silently_augment_network_or_claim_compatibility():
    result=json.loads((OUT/'summary.json').read_text())
    assert result['TFs_with_five_targets_per_sign_in_stored_network']==388
    assert result['TFs_requiring_target_supplementation']==151
    assert result['target_memberships_needed_to_reach_five']==344
    assert result['stored_adjacency_equals_program_membership']
    assert result['synthetic_prediction_max_error_against_original_LatNet_R']<1e-10
    assert not result['target_supplementation_implemented']
    assert not result['patient_expression_prediction_applied']
    assert not result['production_changed']
    assert not result['external_retrieval_run']
