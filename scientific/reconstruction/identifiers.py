"""Invert documented R syntactic names only when the source registry is unambiguous."""
import pandas as pd


def restore_R_names(expression, registry):
    lookup=registry.groupby('R_name').original_symbol.agg(lambda x:set(x))
    rows=[]
    for label in expression.index:
        choices=lookup.get(label,set())
        if len(choices)==1:
            symbol=next(iter(choices))
            status='unchanged_unique' if symbol==label else 'unique_R_syntactic_name_restoration'
        elif choices:
            symbol=None
            status='ambiguous_R_name'
        else:
            symbol=label
            status='unrecognized_preserved_without_conversion'
        rows.append({'source_name':label,'restored_name':symbol,'status':status})
    audit=pd.DataFrame(rows)
    collisions=audit.restored_name.notna()&audit.restored_name.duplicated(keep=False)
    audit['restoration_collision']=collisions
    usable=audit.restored_name.notna()&~collisions
    result=expression.iloc[usable.to_numpy()].copy()
    result.index=audit.loc[usable,'restored_name']
    return result,audit
