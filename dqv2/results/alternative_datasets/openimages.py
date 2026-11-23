"""Measure verification coverage on the two published Open Images V7 validation tables."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
import csv
import json
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
KEY = ['ImageID','LabelName']

def probe(image_id):
    path = 'validation/' + image_id + '.jpg'
    urls = ['https://open-images-dataset.s3.amazonaws.com/'+path,
            'https://s3.amazonaws.com/open-images-dataset/'+path]
    errors = []
    for url in urls:
        try:
            with urlopen(Request(url,headers={'User-Agent':'Dataset-feasibility/1.0'}), timeout=15) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as img:
                img.load()
                assert img.format == 'JPEG'
                size = img.size
                img.convert('RGB').close()
            return [image_id,True,size[0],size[1],len(data),sha256(data).hexdigest(),url,'']
        except (OSError, ValueError, AssertionError) as error:
            errors.append(str(error))
    return [image_id,False,None,None,None,None,urls[0],' | '.join(errors)]

def main():
    machine = pd.read_csv(HERE/'data'/'openimages-val-machine.csv',dtype={'ImageID':str, 'LabelName':str})
    human = pd.read_csv(HERE/'data'/'openimages-val-human.csv',dtype={'ImageID':str, 'LabelName':str})
    assert machine[KEY].notna().all().all() and human[KEY].notna().all().all()
    assert set(human.Confidence.unique()) == {0,1} and set(machine.Source.unique()) == {'machine'}
    m = machine.groupby(KEY,as_index=False).Confidence.max()
    h = human.groupby(KEY).Confidence.agg(['min','max']).reset_index()
    contradictions = h['min'] != h['max']
    valid_h = h[~contradictions]
    j = m.merge(valid_h, on=KEY, validate='one_to_one')
    positive = j['min'] == 1
    negative = j['min'] == 0
    assert len(m) == len(j) + len(m.merge(valid_h[KEY],on=KEY,how='left',indicator=True).query('_merge == "left_only"'))
    assert positive.sum()+negative.sum() == len(j)
    per_image = j.groupby('ImageID')['min'].agg(['min','max'])
    sample = sorted(per_image.index,key=lambda i:sha256(i.encode('ascii')).digest())[:8]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(probe,sample))
    with (HERE/'openimages_image_access.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ImageID','decoded','width','height','bytes','sha256','url','error'])
        writer.writerows(results)
    summary = dict(machine_rows=len(machine),human_rows=len(human),machine_images=int(m.ImageID.nunique()),human_images=int(h.ImageID.nunique()),
                   unique_machine_pairs=len(m),unique_human_pairs=len(h),conflicting_human_pairs=int(contradictions.sum()),
                   machine_pairs_with_clear_human_verdict=len(j),explicitly_positive=int(positive.sum()),explicitly_negative=int(negative.sum()),
                   unmatched_or_ambiguous_machine_pairs=len(m)-len(j),machine_pair_coverage=len(j)/len(m),
                   rejected_fraction_of_verified=float(negative.mean()),images_with_matched_pairs=len(per_image),
                   images_with_both_accepted_and_rejected_machine_suggestions=int(((per_image['min']==0)&(per_image['max']==1)).sum()),
                   decoded_images=sum(row[1] for row in results),image_probes=len(sample),
                   finished_utc=datetime.now(timezone.utc).isoformat())
    (HERE/'openimages_validation_coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__':
    main()
