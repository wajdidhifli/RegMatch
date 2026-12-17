"""Reconstruct raw CCLE activities from measured targets, without changing production.

CoRegNet's available-gene subsetting removes regulator names absent from expression
rows even when their target measurements suffice. This diagnostic evaluates the
Welch statistic explicitly for every stored raw regulator. It is not a new patient
projection contract and cannot infer the missing 32 atlas activities.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from scientific.metrics import sha256, paired_profile_metrics

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'scientific/reports/g1/r_assets'
OUT=ROOT/'scientific/reports/target_support'


def target_support(edges, expression_genes, regulators):
    genes=set(expression_genes)
    rows=[]
    for tf in regulators:
        local=edges[edges.regulator.eq(tf)]
        act=set(local.loc[local.sign.eq(1),'target'])
        rep=set(local.loc[local.sign.eq(-1),'target'])
        a,b=act & genes,rep & genes
        rows.append({'regulator':tf,'regulator_expression_present':tf in genes,
                     'activated_targets_total':len(act),'repressed_targets_total':len(rep),
                     'activated_targets_measured':len(a),'repressed_targets_measured':len(b),
                     'welch_target_eligible_minTarg1':len(a)>1 and len(b)>1,
                     'installed_coregnet_subset_eligible':tf in genes and len(a)>1 and len(b)>1,
                     'missing_activated_targets':';'.join(sorted(act-genes)),
                     'missing_repressed_targets':';'.join(sorted(rep-genes))})
    return pd.DataFrame(rows).set_index('regulator')


def infer_from_measured_targets(expression, edges, regulators):
    """Explicit cohort centering plus Welch, never synthetic expression rows."""
    if expression.isna().any().any() or not expression.index.is_unique:
        raise ValueError('Expression measurements must be finite and have unique genes')
    if not np.isfinite(expression.values).all():
        raise ValueError('Expression measurements must be finite')
    centered=expression.sub(expression.mean(axis=1),axis=0)
    rows=[]
    for tf in regulators:
        local=edges[edges.regulator.eq(tf)]
        act=[g for g in local.loc[local.sign.eq(1),'target'].drop_duplicates() if g in centered.index]
        rep=[g for g in local.loc[local.sign.eq(-1),'target'].drop_duplicates() if g in centered.index]
        if len(act)<2 or len(rep)<2:
            raise ValueError(f'{tf}: insufficient measured targets; do not fill missing activities')
        rows.append(ttest_ind(centered.loc[act].values,centered.loc[rep].values,
                              equal_var=False,axis=0).statistic)
    result=pd.DataFrame(rows,index=regulators,columns=expression.columns)
    if not np.isfinite(result.values).all():
        raise ValueError('Undefined Welch statistic')
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    expression=pd.read_csv(R/'ccle_expression.csv',index_col=0)
    raw=pd.read_csv(R/'ccle_raw_influence.csv',index_col=0)
    direct_r=pd.read_csv(R/'ccle_cohort_centered.csv',index_col=0)
    edges=pd.read_csv(R/'network_edges.csv')
    features=pd.read_csv(ROOT/'scientific/manifests/features_539.csv').regulator.tolist()
    coverage=target_support(edges,expression.index,features)
    coverage['present_in_raw_object']=coverage.index.isin(raw.index)
    coverage.to_csv(OUT/'atlas_target_support.csv')
    reconstructed=infer_from_measured_targets(expression,edges,raw.index)
    reconstructed.to_csv(OUT/'raw_ccle_reconstructed_original_expression_ids.csv')
    shared_ids=raw.columns.intersection(reconstructed.columns)
    partial=paired_profile_metrics(raw[shared_ids],reconstructed[shared_ids])
    partial.to_csv(OUT/'named_41_profiles.csv')
    # Establish a numeric linkage only; do not silently rename the original asset.
    na_errors=(raw.sub(reconstructed['NA'],axis=0)).abs().max(axis=0).sort_values()
    na_errors.rename('max_absolute_error_against_expression_NA').to_csv(OUT/'NA_numeric_linkage.csv')
    if na_errors.index[0]!='LN235' or na_errors.iloc[0]>1e-10 or na_errors.iloc[1]<1:
        raise ValueError('Expected unique numerical linkage not demonstrated')
    crosswalk=pd.DataFrame({'expression_id':expression.columns,
        'stored_profile_id':['LN235' if c=='NA' else c for c in expression.columns],
        'linkage_evidence':['unique full-592-feature numerical reconstruction; biological identity not independently verified'
                            if c=='NA' else 'identifier match after existing punctuation normalization' for c in expression.columns]})
    crosswalk.to_csv(OUT/'numeric_crosswalk.csv',index=False)
    linked=reconstructed.rename(columns=dict(zip(crosswalk.expression_id,crosswalk.stored_profile_id)))
    full=paired_profile_metrics(raw,linked)
    full.to_csv(OUT/'numerically_linked_42_profiles.csv')
    insufficient=coverage[~coverage.welch_target_eligible_minTarg1]
    dropped_tf=coverage[coverage.welch_target_eligible_minTarg1 & ~coverage.regulator_expression_present]
    source_paths=[R/'ccle_expression.csv',R/'network_edges.csv',R/'ccle_raw_influence.csv',
                  ROOT/'scientific/reports/source_recovery/CoRegNet_subsigrns.R',Path(__file__)]
    summary={
        'raw_features_reconstructed':len(raw),'numerically_linked_models':len(linked.columns),
        'median_pearson':float(full.pearson.median()),'median_ccc':float(full.ccc.median()),
        'max_absolute_error':float(full.max_absolute_error.max()),
        'mean_absolute_error':float(full.mae.mean()),
        'target_coverage_insufficient_atlas_features':insufficient.index.tolist(),
        'target_eligible_but_regulator_name_absent':dropped_tf.index.tolist(),
        'direct_r_output_identity_set_reproduced':set(coverage.index[coverage.installed_coregnet_subset_eligible])==set(features)&set(direct_r.index),
        'NA_linkage_max_absolute_error':float(na_errors.iloc[0]),
        'NA_linkage_next_best_max_error':float(na_errors.iloc[1]),
        'NA_biological_identity_status':'not independently verified; numeric correspondence to stored LN235 established',
        'published_patient_projection_status':'Unresolved',
        'joint_model_generation_status':'not recoverable from available construction code',
        'production_changed':False,'external_retrieval_run':False,
        'sha256':{str(p.relative_to(ROOT)):sha256(p) for p in source_paths}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
