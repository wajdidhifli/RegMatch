from pathlib import Path
import json
import pandas as pd
from scientific.reconstruction.identifiers import restore_R_names

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/published_pipeline'


def test_R_name_restoration_is_unique_and_does_not_guess_ambiguous_symbols():
    registry=pd.DataFrame({'original_symbol':['NKX2-5','A-B','A.B','GENE'],
                           'R_name':['NKX2.5','A.B','A.B','GENE']})
    expression=pd.DataFrame({'sample':[1.,2.,3.,4.]},index=['NKX2.5','A.B','GENE','unknown'])
    restored,audit=restore_R_names(expression,registry)
    assert restored.index.tolist()==['NKX2-5','GENE','unknown']
    assert restored.loc['NKX2-5','sample']==1.
    assert audit.loc[audit.source_name.eq('A.B'),'status'].iloc[0]=='ambiguous_R_name'


def test_all_pinned_atlas_sources_recovered_without_claiming_version_equivalence():
    source=ROOT/'scientific/sources/gliovis'
    manifest=json.loads((source/'repository_manifest.json').read_text())
    receipt=json.loads((source/'download_receipt.json').read_text())
    assert len(manifest['datasets'])==16 and len(receipt)==16
    if all((source/(r['study']+'.Rds')).exists() for r in receipt):
        assert all((source/(r['study']+'.Rds')).stat().st_size==r['bytes'] for r in receipt)
    summary=json.loads((OUT/'gliovis_recovery_summary.json').read_text())
    assert summary['atlas_profiles_linked']==1608
    assert len(summary['missing_atlas_profiles'])==4
    assert not summary['historical_release_equivalence_verified']
    assert not summary['external_retrieval_run']


def test_patient_probe_does_not_misrepresent_simplified_inference_as_complete_reproduction():
    summary=json.loads((OUT/'Gill_probe_summary.json').read_text())
    assert summary['restored_gene_names']>0
    assert len(summary['diagnostics'])==4
    assert all(x['patients_compared']==75 for x in summary['diagnostics'])
    assert all('not applied' in x['status'] for x in summary['diagnostics'])
    assert not summary['final_centering_selected']
    assert summary['published_space_compatibility']=='Unresolved'
    assert not summary['production_changed']
