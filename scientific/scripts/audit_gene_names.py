"""Conservative coverage audit using the repository's own HGNC conversion snapshot.

Both network targets and expression labels are canonicalized; no values are imputed.
All ambiguous aliases, duplicate mapped expression genes and conflicting signed
targets are explicitly excluded from this diagnostic, not silently merged.
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from scientific.metrics import sha256
from scientific.scripts.audit_target_support import target_support

ROOT=Path(__file__).resolve().parents[2]
parent = ROOT.parent
cregmap = Path(os.environ.get("GBM_CREGMAP_ROOT") or (parent if (parent / "GBMcRegMap").is_dir() else parent / "gbm-cregmap"))
OUT=ROOT/'scientific/reports/gene_names'


def resolver(approved_table, synonym_table):
    approved=set(approved_table.approved_symbol.dropna().astype(str))
    mapping={}
    for alias,group in synonym_table.dropna().groupby('source_identifier'):
        mapping[str(alias)]=set(group.approved_symbol.astype(str))
    def resolve(value):
        value=str(value).strip()
        if value in approved:
            return value,'approved_symbol'
        choices=mapping.get(value,set())
        if len(choices)==1:
            return next(iter(choices)),'unique_stored_synonym'
        return None,'ambiguous_stored_synonym' if choices else 'unmapped'
    return resolve


def canonical_network(edges, resolve):
    mapped=edges.copy()
    mapped['original_target']=mapped.target
    values=[resolve(g) for g in mapped.target]
    mapped['target']=[v[0] for v in values]
    mapped['name_status']=[v[1] for v in values]
    eligible=mapped.dropna(subset=['target']).copy()
    conflict=eligible.groupby(['regulator','target']).sign.nunique()
    conflict=set(conflict[conflict>1].index)
    eligible=eligible.loc[[ (tf,g) not in conflict for tf,g in zip(eligible.regulator,eligible.target)]]
    return eligible[['regulator','target','sign']].drop_duplicates(),mapped,conflict


def expression_labels(frame, resolve):
    numeric=frame.apply(pd.to_numeric,errors='coerce')
    values=[resolve(g) for g in frame.index]
    labels=pd.DataFrame({'source_row':range(len(frame)),'original_gene':frame.index,
        'canonical_gene':[v[0] for v in values],'name_status':[v[1] for v in values],
        'finite_row':np.isfinite(numeric.to_numpy()).all(axis=1)})
    labels['canonical_collision']=labels.canonical_gene.notna() & labels.canonical_gene.duplicated(keep=False)
    labels['diagnostic_usable']=labels.canonical_gene.notna() & ~labels.canonical_collision & labels.finite_row
    return set(labels.loc[labels.diagnostic_usable,'canonical_gene']),labels


def main():
    approved=pd.read_csv(OUT/'hgnc_symbol.1.csv',keep_default_na=False)
    synonyms=pd.read_csv(OUT/'external_synonym.csv',keep_default_na=False)
    resolve=resolver(approved,synonyms)
    edges=pd.read_csv(ROOT/'scientific/reports/g1/r_assets/network_edges.csv')
    mapped_edges,network_audit,conflicts=canonical_network(edges,resolve)
    network_audit.to_csv(OUT/'network_target_names.csv',index=False)
    features=pd.read_csv(ROOT/'scientific/manifests/features_539.csv').regulator.tolist()
    summary={}
    gill_sets=[]
    raw_gill_sets=[]
    for path in sorted(ROOT.glob('GSE59612_*glioma_FPKM.txt.gz')):
        frame=pd.read_csv(path,sep='\t',index_col=0,low_memory=False)
        genes,audit=expression_labels(frame,resolve)
        audit.to_csv(OUT/(path.name.removesuffix('.txt.gz')+'_names.csv'),index=False)
        gill_sets.append(genes)
        n=frame.apply(pd.to_numeric,errors='coerce')
        raw_gill_sets.append(set(n.index[~n.index.duplicated(keep=False) & np.isfinite(n.values).all(axis=1)]))
    sources={'Gill':(set.intersection(*raw_gill_sets),set.intersection(*gill_sets))}
    ccle_path=ROOT/'scientific/reports/g1/r_assets/ccle_expression.csv'
    ccle=pd.read_csv(ccle_path,index_col=0)
    genes,audit=expression_labels(ccle,resolve)
    audit.to_csv(OUT/'ccle_expression_names.csv',index=False)
    sources['CCLE']=(set(ccle.index),genes)
    for label,(original_genes,mapped_genes) in sources.items():
        before=target_support(edges,original_genes,features)
        after=target_support(mapped_edges,mapped_genes,features)
        table=before[['welch_target_eligible_minTarg1']].rename(columns={'welch_target_eligible_minTarg1':'supported_before'})
        table=table.join(after[['activated_targets_measured','repressed_targets_measured','welch_target_eligible_minTarg1']].rename(columns={'welch_target_eligible_minTarg1':'supported_after'}))
        table.to_csv(OUT/f'{label}_coverage_before_after.csv')
        summary[label]={'supported_before':int(table.supported_before.sum()),
            'supported_after_conservative_mapping':int(table.supported_after.sum()),
            'recovered_TFs':table.index[~table.supported_before & table.supported_after].tolist(),
            'lost_TFs_due_to_mapping_ambiguity_or_collision':table.index[table.supported_before & ~table.supported_after].tolist(),
            'remaining_unsupported_TFs':table.index[~table.supported_after].tolist()}
    summary['snapshot_status']='Repository geneConversionDB; release/date unknown; diagnostic only, not a current HGNC-certified mapping'
    summary['conflicting_regulator_canonical_target_pairs']=len(conflicts)
    summary['imputation_performed']=False
    summary['historical_imputation_established']=False
    summary['production_changed']=False
    summary['external_retrieval_run']=False
    paths=[cregmap / 'GBMcRegMap/data/geneConversionDB.rda',OUT/'hgnc_symbol.1.csv',OUT/'external_synonym.csv',Path(__file__)]
    summary['source_sha256']={os.path.relpath(p, ROOT):sha256(p) for p in paths}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
