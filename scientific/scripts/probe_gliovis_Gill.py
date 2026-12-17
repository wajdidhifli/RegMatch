"""Patient-only numeric reconstruction probe; no imputation, augmentation or retrieval.

Two explicitly named centering scopes and target minimums are diagnostics against
stored values, not selected final preprocessing. No external paired data is read.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from scientific.reconstruction.identifiers import restore_R_names
from scientific.metrics import paired_profile_metrics,sha256

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/published_pipeline'


def main():
    path=OUT/'gliovis/Gill_expression.csv.gz'
    registry=pd.read_csv(OUT/'R_name_registry.csv',keep_default_na=False)
    source=pd.read_csv(path,index_col=0)
    expression,audit=restore_R_names(source,registry)
    audit.to_csv(OUT/'Gill_R_name_restoration.csv',index=False)
    links=pd.read_csv(OUT/'gliovis/atlas_sample_links.csv').query('study == "Gill"')
    mapping=dict(zip(links.source_sample_id,links.atlas_id))
    atlas=pd.read_csv(ROOT/'patient_influence_full.csv',index_col=0)
    edges=pd.read_csv(ROOT/'scientific/reports/g1/r_assets/network_edges.csv')
    results=[]
    for scope,frame in [('all_source_profiles',expression),('atlas_profiles_only',expression[list(mapping)])]:
        centered=frame.sub(frame.mean(axis=1),axis=0)
        for minimum in [2,5]:
            rows={}
            nonfinite=[]
            for tf in atlas.index:
                local=edges[edges.regulator.eq(tf)]
                act=[g for g in local.loc[local.sign.eq(1),'target'].unique() if g in centered.index]
                rep=[g for g in local.loc[local.sign.eq(-1),'target'].unique() if g in centered.index]
                if len(act)<minimum or len(rep)<minimum:continue
                with np.errstate(divide='ignore',invalid='ignore'):
                    values=ttest_ind(centered.loc[act].values,centered.loc[rep].values,equal_var=False,axis=0).statistic
                value=pd.Series(values,index=centered.columns).reindex(list(mapping))
                if not np.isfinite(value).all():
                    nonfinite.append(tf)
                else:rows[tf]=value.to_numpy()
            predicted=pd.DataFrame(rows,index=[mapping[c] for c in mapping]).T
            label=f'Gill_{scope}_minimum{minimum}_unaugmented'
            predicted.to_csv(OUT/(label+'_influence.csv'))
            measured=atlas.loc[predicted.index,predicted.columns]
            metrics=paired_profile_metrics(measured,predicted)
            metrics.to_csv(OUT/(label+'_comparison.csv'))
            results.append({'scope':scope,'minimum_measured_targets_per_sign':minimum,
                'TFs_compared':len(predicted),'patients_compared':len(predicted.columns),
                'TFs_excluded_for_nonfinite_statistics':nonfinite,
                'median_pearson':float(metrics.pearson.median()),'median_CCC':float(metrics.ccc.median()),
                'max_absolute_error':float(metrics.max_absolute_error.max()),
                'mean_absolute_error':float(metrics.mae.mean()),
                'status':'simplified diagnostic; published R2 supplementation/LatNet/median stages not applied'})
    summary={'restored_gene_names':int(audit.status.eq('unique_R_syntactic_name_restoration').sum()),
        'ambiguous_names_excluded':int(audit.status.eq('ambiguous_R_name').sum()),
        'diagnostics':results,'final_centering_selected':False,'published_space_compatibility':'Unresolved',
        'production_changed':False,'external_retrieval_run':False,
        'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in [path,OUT/'R_name_registry.csv',Path(__file__)]}}
    (OUT/'Gill_probe_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
