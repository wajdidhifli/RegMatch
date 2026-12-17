"""Audit required published stages, without inventing target supplements or patient preprocessing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scientific.reconstruction.latnet import members,fit_prediction
from scientific.metrics import sha256,paired_profile_metrics

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/published_pipeline'


def main():
    p=pd.read_csv(OUT/'stored_regulatory_programs.csv')
    original_edges=pd.read_csv(ROOT/'scientific/reports/g1/r_assets/network_edges.csv')
    features=pd.read_csv(ROOT/'scientific/manifests/features_539.csv').regulator.tolist()
    rows=[]
    for r in p.itertuples():
        for sign,group in [(1,members(r.coact)),(-1,members(r.corep))]:
            for tf in group:rows.append((tf,r.Target,sign))
    edges=pd.DataFrame(rows,columns=['regulator','target','sign']).drop_duplicates()
    exact=set(map(tuple,edges.values))==set(map(tuple,original_edges[['regulator','target','sign']].values))
    counts=edges.groupby(['regulator','sign']).target.nunique().unstack(fill_value=0).reindex(features,fill_value=0)
    required=pd.DataFrame({'activated_targets':counts[1],'repressed_targets':counts[-1]})
    required['additional_activated_to_five']=(5-required.activated_targets).clip(lower=0)
    required['additional_repressed_to_five']=(5-required.repressed_targets).clip(lower=0)
    required.to_csv(OUT/'five_target_stage_requirements.csv')
    ref=pd.read_csv(ROOT/'scientific/reports/g1/r_assets/ccle_expression.csv',index_col=0)
    gill=pd.read_csv(ROOT/'scientific/manifests/reconstruction/gill_unambiguous_target_support.csv',index_col=0)
    gill_genes=set()
    # The matrix's exact conservative gene universe was recorded per expression row.
    sets=[]
    for path in sorted((ROOT/'scientific/reports/gene_names').glob('GSE59612_*_names.csv')):
        a=pd.read_csv(path)
        # Before naming reconciliation: use original unambiguous finite symbols only.
        duplicated=a.original_gene.duplicated(keep=False)
        sets.append(set(a.loc[~duplicated & a.finite_row,'original_gene']))
    if len(sets)!=2:raise ValueError('Both Gill gene inventories are required')
    gill_genes=set.intersection(*sets)
    targets=set(edges[edges.regulator.isin(features)].target)
    availability=[]
    for r in p.itertuples():
        if r.Target not in targets:continue
        predictors=set(members(r.coact)+members(r.corep))
        missing_ref=({r.Target}|predictors)-set(ref.index)
        missing_query=predictors-gill_genes
        availability.append({'target':r.Target,'stored_R2':r.R2,
            'missing_in_Gill':r.Target not in gill_genes,
            'missing_reference_genes':';'.join(sorted(missing_ref)),
            'missing_query_predictors':';'.join(sorted(missing_query)),
            'structurally_predictable_from_current_sources':not missing_ref and not missing_query,
            'status':'structural feasibility only; units/transfer accuracy not verified'})
    availability=pd.DataFrame(availability)
    availability.to_csv(OUT/'LatNet_target_reference_availability.csv',index=False)
    # Independent numerical agreement with the original R routine.
    x=pd.read_csv(OUT/'latnet_fixture_reference.csv',index_col=0)
    q=pd.read_csv(OUT/'latnet_fixture_query.csv',index_col=0)
    model=fit_prediction({'Target':'Y','coact':'A B','corep':'R'},x,
        donors={c:c for c in x},domain='synthetic_verification',reference_sha256=sha256(OUT/'latnet_fixture_reference.csv'))
    expected=pd.read_csv(OUT/'latnet_original_predictions.csv').set_index('sample').prediction
    actual=model.predict(q,domain=model.domain)
    error=float((actual-expected).abs().max())
    if error>1e-10:raise ValueError('LatNet adapter differs from archived R implementation')
    (OUT/'synthetic_frozen_model.json').write_text(json.dumps(model.manifest(),indent=2)+'\n')
    # Numeric feasibility: leave-one-column-out predictions for genes absent in Gill
    # but measurable in CCLE. Network was inferred from CCLE: not independent biological validation.
    diagnostic=availability[availability.missing_in_Gill & availability.structurally_predictable_from_current_sources]
    reports=[]
    reference_digest=sha256(ROOT/'scientific/reports/g1/r_assets/ccle_expression.csv')
    for target in diagnostic.target:
        program=p[p.Target.eq(target)].iloc[0]
        needed=[target,*dict.fromkeys(members(program.coact)+members(program.corep))]
        local=ref.loc[list(dict.fromkeys(needed))]
        predictions=[]
        try:
            for heldout in ref:
                training=local.drop(columns=heldout)
                fitted=fit_prediction(program,training,donors={c:c for c in training},
                    domain='CCLE_as_distributed_numeric_audit',reference_sha256=reference_digest+':exclude:'+heldout)
                predictions.append(fitted.predict(local[[heldout]].drop(index=target),domain=fitted.domain,
                                                  evaluation_donors=[heldout]).iloc[0])
            y=ref.loc[target].values
            pred=np.array(predictions)
            corr=float(np.corrcoef(y,pred)[0,1]) if np.std(y)>0 and np.std(pred)>0 else None
            reports.append({'target':target,'completed_folds':len(pred),'pearson':corr,
                'rmse':float(np.sqrt(np.mean((y-pred)**2))),'status':'conditional CCLE prediction diagnostic; not independent validation'})
        except ValueError as exc:
            reports.append({'target':target,'completed_folds':len(predictions),'status':str(exc)})
    pd.DataFrame(reports).to_csv(OUT/'CCLE_missing_target_prediction_diagnostic.csv',index=False)
    unavailable=availability[availability.missing_in_Gill]
    summary={'published_minimum_target_group_size':5,
        'stored_programs':len(p),'unique_program_per_target':not p.Target.duplicated().any(),
        'stored_adjacency_equals_program_membership':exact,
        'TFs_with_five_targets_per_sign_in_stored_network':int(((counts[1]>=5)&(counts[-1]>=5)).sum()),
        'TFs_requiring_target_supplementation':int(((counts[1]<5)|(counts[-1]<5)).sum()),
        'target_memberships_needed_to_reach_five':int(required[['additional_activated_to_five','additional_repressed_to_five']].values.sum()),
        'initial_alternative_programs_recovered':False,
        'missing_Gill_network_targets':len(unavailable),
        'structurally_predictable_missing_targets':int(unavailable.structurally_predictable_from_current_sources.sum()),
        'missing_targets_not_measured_in_reference':int(unavailable.missing_reference_genes.str.len().gt(0).sum()),
        'synthetic_prediction_max_error_against_original_LatNet_R':error,
        'CCLE_diagnostic_genes_attempted':len(reports),
        'CCLE_diagnostic_genes_completing_all_folds':sum(r.get('completed_folds')==len(ref.columns) for r in reports),
        'patient_expression_prediction_applied':False,
        'publication_space_compatibility':'Unresolved',
        'target_supplementation_implemented':False,
        'production_changed':False,'external_retrieval_run':False}
    sources=[Path(__file__),ROOT/'scientific/reconstruction/latnet.py',
        ROOT/'scientific/sources/published_methods/LatNet.R',OUT/'stored_regulatory_programs.csv',
        ROOT/'scientific/reports/g1/r_assets/ccle_expression.csv']
    summary['sha256']={str(path.relative_to(ROOT)):sha256(path) for path in sources}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
