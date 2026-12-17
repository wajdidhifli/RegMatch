from pathlib import Path
import json
import pandas as pd
from scientific.scripts.audit_gene_names import resolver, canonical_network, expression_labels


def conversion():
    approved=pd.DataFrame({'approved_symbol':['A','B','C']})
    synonyms=pd.DataFrame({'approved_symbol':['A','A','B','C'],
                          'source_identifier':['oldA','ambiguous','ambiguous','A']})
    return resolver(approved,synonyms)


def test_approved_priority_ambiguous_aliases_and_duplicate_measurements():
    resolve=conversion()
    assert resolve('A')==('A','approved_symbol')
    assert resolve('oldA')==('A','unique_stored_synonym')
    assert resolve('ambiguous')==(None,'ambiguous_stored_synonym')
    assert resolve('unknown')==(None,'unmapped')
    frame=pd.DataFrame({'s1':[1.,2.,3.], 's2':[2.,3.,4.]},index=['A','oldA','B'])
    genes,audit=expression_labels(frame,resolve)
    assert genes=={'B'}
    assert audit.canonical_collision.sum()==2
    assert not audit.loc[audit.canonical_gene.eq('A'),'diagnostic_usable'].any()


def test_gene_aliases_cannot_create_opposing_edges_for_the_same_measured_gene():
    edges=pd.DataFrame({'regulator':['TF','TF','TF'],'target':['A','oldA','B'],'sign':[1,-1,1]})
    mapped,audit,conflicts=canonical_network(edges,conversion())
    assert conflicts=={('TF','A')}
    assert mapped.target.tolist()==['B']


def test_local_mapping_audit_is_not_imputation_or_production_adoption():
    root=Path(__file__).resolve().parents[2]
    result=json.loads((root/'scientific/reports/gene_names/summary.json').read_text())
    assert result['Gill']['supported_before']==509
    assert result['Gill']['supported_after_conservative_mapping']==518
    assert result['CCLE']['supported_before']==507
    assert result['CCLE']['supported_after_conservative_mapping']==510
    assert not result['imputation_performed']
    assert not result['historical_imputation_established']
    assert not result['production_changed']
    assert not result['external_retrieval_run']
