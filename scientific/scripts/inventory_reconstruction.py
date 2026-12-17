"""Local reconstruction feasibility only. Never fits on paired test expression."""
from pathlib import Path
import csv
import gzip
import json
import re
import importlib.metadata
import numpy as np
import pandas as pd
from scientific.metrics import sha256
from scientific.scripts.audit_target_support import target_support

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/reconstruction'
MAN=ROOT/'scientific/manifests/reconstruction'


def series_header(path):
    fields={}
    has_values=False
    with gzip.open(path,'rt') as handle:
        for line in handle:
            if line.startswith('!series_matrix_table_begin'):
                next(handle,None)
                first=next(handle,'')
                has_values=bool(first.strip()) and not first.startswith('!series_matrix_table_end')
                break
            if line.startswith(('!Sample_title\t','!Sample_geo_accession\t',
                                '!Sample_platform_id\t','!Sample_characteristics_ch1\t',
                                '!Sample_data_processing\t','!Series_supplementary_file\t')):
                row=next(csv.reader([line],delimiter='\t'))
                fields.setdefault(row[0],[]).append(row[1:])
    return fields,has_values


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    MAN.mkdir(parents=True,exist_ok=True)
    atlas=set(pd.read_csv(ROOT/'patient_influence_full.csv',index_col=0,nrows=0).columns)
    rows,assets=[] ,[]
    processing=[]
    for path in sorted(ROOT.glob('*series_matrix.txt.gz')):
        header,values=series_header(path)
        ids=header.get('!Sample_geo_accession',[[]])[0]
        titles=header.get('!Sample_title',[[]])[0]
        platforms=header.get('!Sample_platform_id',[['unknown']*len(ids)])[0]
        study=re.match(r'GSE\d+',path.name).group()
        for gsm,title,platform in zip(ids,titles,platforms):
            matches=[(gsm,'GSM'),(title,'title')]
            for candidate,kind in matches:
                if candidate in atlas:
                    rows.append({'atlas_id':candidate,'gsm':gsm,'deposited_title':title,
                        'identity_link':kind,'study':study,'platform':platform,
                        'series_file':path.name,'series_has_expression_values':values,
                        'donor_identity_status':'not verified; do not substitute sample identity for donor identity'})
        assets.append({'path':path.name,'study':study,'samples_in_metadata':len(ids),
                       'series_has_expression_values':values,'sha256':sha256(path)})
        processing.append({'file':path.name,'declared_processing':header.get('!Sample_data_processing',[]),
                           'declared_supplements':header.get('!Series_supplementary_file',[])})
    links=pd.DataFrame(rows)
    links.to_csv(MAN/'local_atlas_sample_links.csv',index=False)
    pd.DataFrame(assets).to_csv(MAN/'local_series_assets.csv',index=False)
    (OUT/'deposited_processing.json').write_text(json.dumps(processing,indent=2)+'\n')
    studies=pd.read_csv(ROOT/'scientific/reports/point1_model_representation/atlas_studies.csv')
    studies['exact_local_series_present']=studies['Accession number'].isin([a['study'] for a in assets])
    studies['unit_processing_donor_verification']='pending; platform labels alone are not sufficient'
    studies.to_csv(MAN/'atlas_study_recovery.csv',index=False)
    edges=pd.read_csv(ROOT/'scientific/reports/g1/r_assets/network_edges.csv')
    features=pd.read_csv(ROOT/'scientific/manifests/features_539.csv').regulator.tolist()
    quality=[]
    gene_sets=[]
    gill_headers=set()
    for path in sorted(ROOT.glob('GSE59612_*glioma_FPKM.txt.gz')):
        frame=pd.read_csv(path,sep='\t',index_col=0,low_memory=False)
        numeric=frame.apply(pd.to_numeric,errors='coerce')
        duplicates=frame.index.duplicated(keep=False)
        nonnumeric=numeric.isna().any(axis=1)
        bad=[]
        for i in np.flatnonzero(nonnumeric.to_numpy()):
            for col in frame.columns[numeric.iloc[i].isna()]:
                bad.append({'row':int(i),'gene':str(frame.index[i]),'sample':col,'value':str(frame.iloc[i][col])})
        clean=numeric.loc[~duplicates & ~nonnumeric]
        gene_sets.append(set(clean.index))
        gill_headers.update(frame.columns)
        quality.append({'file':path.name,'source_sha256':sha256(path),'rows':len(frame),
                        'profiles':len(frame.columns),'duplicate_symbol_rows':int(duplicates.sum()),
                        'nonnumeric_cells':bad,'unambiguous_finite_gene_rows':len(clean),
                        'coverage_audit_policy':'exclude all duplicated symbols and nonfinite rows; not adopted as final preprocessing'})
    common=set.intersection(*gene_sets)
    coverage=target_support(edges,common,features)
    coverage.to_csv(MAN/'gill_unambiguous_target_support.csv')
    gill_links=links[links.study.eq('GSE59612') & links.deposited_title.isin(gill_headers)]
    gill_links.to_csv(MAN/'gill_expression_sample_links.csv',index=False)
    gill_series=links[links.study.eq('GSE59612')].copy()
    proposed=[]
    for expression_id in sorted(gill_headers-set(gill_series.deposited_title)):
        if expression_id.endswith('Human'):
            candidates=gill_series[gill_series.deposited_title.eq(expression_id[:-5])]
            if len(candidates)==1:
                row=candidates.iloc[0]
                proposed.append({'expression_column':expression_id,'proposed_geo_title':row.deposited_title,
                    'proposed_atlas_id':row.atlas_id,'linkage_rule':'remove literal trailing Human; unique deposited title',
                    'status':'candidate identifier reconciliation; not independently confirmed'})
    pd.DataFrame(proposed).to_csv(MAN/'gill_candidate_identifier_links.csv',index=False)
    (OUT/'gill_input_quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    summary={'status':'reconstruction feasibility; no final reference fitted or adopted',
        'exactly_linked_local_atlas_profiles':int(links.atlas_id.nunique()),
        'local_series_value_linked_profiles':int(links.loc[links.series_has_expression_values,'atlas_id'].nunique()),
        'gill_available_tumor_expression_profiles':len(gill_headers),
        'gill_exact_atlas_links':len(gill_links),
        'gill_proposed_Human_suffix_links':len(proposed),
        'gill_unambiguous_finite_gene_intersection':len(common),
        'gill_supported_requested_TFs_after_diagnostic_filter':int(coverage.welch_target_eligible_minTarg1.sum()),
        'gill_requested_TFs':len(features),
        'gill_full_539_coverage':bool(coverage.welch_target_eligible_minTarg1.all()),
        'important':'Input availability is not numerical compatibility, donor independence or accepted preprocessing',
        'external_test_expression_read':False,'external_retrieval_run':False,'production_changed':False}
    (OUT/'feasibility.json').write_text(json.dumps(summary,indent=2)+'\n')
    audit_sources=[ROOT/p for p in ['scientific/config/reconstruction_v1.json',
        'scientific/reconstruction/frozen.py','scientific/reconstruction/PROTOCOL_v1.md',
        'scientific/manifests/features_539.csv','patient_influence_full.csv',
        'scientific/reports/g1/r_assets/network_edges.csv']]
    audit_sources+=[Path(__file__)]+list(ROOT.glob('GSE59612_*glioma_FPKM.txt.gz'))+list(MAN.glob('*.csv'))
    run={'stage':'reconstruction_feasibility','date':'2026-11-15','seed':20261115,
         'final_reference_fitted':False,'external_benchmark_locked':False,
         'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy']},
         'sha256':{str(p.relative_to(ROOT)):sha256(p) for p in audit_sources},
         'production_files_sha256':{n:sha256(ROOT/n) for n in ['app.py','core.py','infer_influence.R','visualization.py']}}
    (OUT/'run_manifest.json').write_text(json.dumps(run,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
