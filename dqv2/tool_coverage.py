"""Describe the scope of the twelve reproducible tool families on original source row IDs."""
import json
from pathlib import Path
import pandas as pd
from function_semantics import collect, ROOT, OUT

def main():
    bank = collect()
    frame = pd.read_csv(OUT/'tool_fixture_rows.csv', dtype={'source_id':str})
    chosen = frame.loc[frame.method == 'learned_same_signals']
    paths = {'xLAM':ROOT/'upload'/'xlam_function_calling_60k.json',
             'APIGen-MT':ROOT/'audit'/'data'/'apigen-mt_5k.json'}
    counts=[]
    for source, path in paths.items():
        n=len(json.loads(path.read_bytes()))
        eligible={(row[1], key) for family in bank.values() for key,row in family.items() if row[0]==source}
        unique_rows=len({row for row,_ in eligible})
        unique_requests=len({key for _,key in eligible})
        sample=chosen[chosen.source==source]
        counts.append(dict(source=source, source_records=n, covered_source_records=unique_rows,
                           covered_record_pct=100*unique_rows/n, eligible_unique_requests=unique_requests,
                           sampled_cases=len(sample), sampled_distinct_source_records=sample.source_id.nunique()))
    out=pd.DataFrame(counts)
    out.to_csv(OUT/'tool_coverage.csv',index=False)
    print(out.to_string(index=False))

if __name__=='__main__':
    main()
