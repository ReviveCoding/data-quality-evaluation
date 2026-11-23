"""Independently check test verdicts, realized budgets and the conditional paired intervals."""
from collections import Counter
from datetime import datetime, timezone
import csv
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from openimages_policy_data import CACHE, OUT

def write_report(stats, sources, counts, check):
    when=datetime.fromisoformat(stats['finished_utc']).astimezone(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
    net, harm = stats['conditional_95']['net'], stats['conditional_95']['harm']
    averages=stats['mean_by_policy']
    rows=[]
    for seed in (17,29,43):
        sub=counts[counts.seed==seed].set_index('policy')
        g,u=sub.loc['gain'],sub.loc['uncertain']
        rows.append(f'| {seed} | {int(g.init_rejected)} | {int(g.fixed)} / {int(g.harmed)} | {int(u.fixed)} / {int(u.harmed)} | {g.net-u.net:+.2f} |')
    pct=100*stats['rejected']/stats['valid']
    text=f'''### Open Images V7 공식 테스트 분할의 검수 정책 실험

{when} 미 동부시간 집계. 테스트 분할에서 기계 태그와 사람 판정이 모두 있는 이미지 중 사전에 정한 개념에 해당하는 이미지는 {sources['unique_eligible_images']:,}장이었다. 공통 태그 47개와 두 모델의 클래스 대응표를 테스트 판정값 조회 전에 고정했다. 이미지마다 기계가 붙인 태그 중 기준에 맞으면서 기계 신뢰도가 가장 낮은 하나를 선택했다. 이미지 ID 해시 순서대로 {sources['examined']:,}장을 확인하여 서로 다른 평가 입력 {stats['N']:,}장을 확보했다. 표본에는 공통 태그 중 {stats['unique_tags']}개가 등장했다. 사람이 기각한 원래 태그는 {stats['rejected']:,}/{stats['valid']:,}건({pct:.2f}%)이었다. 불일치하는 복수 판정 또는 판정 누락은 {stats['unknown']}건이었다. [Open Images 공식 이미지·주석 배포처](https://storage.googleapis.com/openimages/web/download_v7.html)

정책별·시드별로 과거 사람 판정 {stats['per_arm_budget']['historical_human_verdicts']}건을 조회했다. 그중 {stats['per_arm_budget']['initial_random']}건은 무작위 초기 감사다. ResNet-18은 {stats['N']:,}장 전체를 실제 추론했고, 추가 Wide-ResNet-50-2는 각 정책·시드가 선택한 {stats['per_arm_budget']['wide_resnet']}장에만 점수를 제공했다. 여러 정책과 시드에서 동시에 선택한 이미지의 계산을 공유해 추가 모델이 실제로 처리한 고유 이미지는 {stats['cnn_wide_unique']:,}장이었다. 태그 유지·삭제의 판단에는 공개된 기계 신뢰도와 사전 대응표로 합한 모델 확률을 사용했다. 넓은 태그의 점수는 대응하는 ImageNet 세부 클래스에서 얻은 시각적 근거다. 실행은 Intel Xeon Platinum 8573C 작업공간 CPU, 이미지 모델당 2스레드, Python {stats['software']['python']}, PyTorch {stats['software']['torch']}에서 수행했다. [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Wide-ResNet-50-2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)

| 감사 시드 | 초기 감사에서 기각된 태그 | 예상 이득 배정의 수정 / 손상 | 불확실도 배정의 수정 / 손상 | 추가 순수정, 1,000장당 |
|---:|---:|---:|---:|---:|
'''+'\n'.join(rows)+f'''

세 시드 평균 순수정은 예상 이득 배정 {averages['gain']['net']:+.2f}건, 불확실도 배정 {averages['uncertain']['net']:+.2f}건(1,000장당)이었다. 정책 간 짝 차이는 {net[0]:+.2f}건(조건부 95% 신뢰구간 {net[1]:+.2f}~{net[2]:+.2f})이었다. 원래 태그를 사람이 인정한 이미지 1,000장당 추가 손상 차이는 {harm[0]:+.2f}건({harm[1]:+.2f}~{harm[2]:+.2f})이었다. 두 정책의 최종 정오 판정이 달랐던 이미지 수는 시드 순서대로 {', '.join(str(s['different_final_verdicts']) for s in check)}장이었다. 신뢰구간은 관측된 세 시드의 결정을 고정하고 동일 이미지를 짝지어 10,000회 재표집한 값이다. 원천 CSV와 저장된 행동을 별도로 읽어 판정, 예산, 점추정치와 구간을 검산했다.

이 결과의 적용 범위는 사람이 판정한 기계 제안 태그 한 개의 유지·삭제다. 검증 분할의 주석 연결 통계, CIFAR-10.1의 분류 정확도, 캐시 없는 추론 시간, ImageNet ReaL의 주 판정은 각각 별도 결과로 기록한다. 고정 설계, 이미지 ID, 입력 픽셀 해시, 정책별 행동과 검산은 ZIP의 dqv2/results/openimages_policy에 수록했다.
'''
    dest=OUT.parent/'alternative_datasets'/'openimages_test_ko.md'
    dest.write_text(text,encoding='utf-8')

def bootstrap_pair(change, den):
    keys=Counter((round(float(x),9),int(y)) for x,y in zip(change,den))
    values=np.array(sorted(keys),float)
    weights=np.array([keys[(x,int(y))] for x,y in values],float)
    rng=np.random.default_rng(5617)
    res=[]
    for _ in range(20):
        samples=rng.multinomial(len(den),weights/weights.sum(),size=500)
        sums=samples@values
        res.extend(1000*sums[:,0]/np.maximum(sums[:,1],1))
    return [1000*np.sum(change)/np.sum(den), *np.quantile(res,[.025,.975]).tolist()]

def main():
    d=np.load(OUT/'decisions.npz',allow_pickle=False)
    cohort=pd.read_csv(OUT/'cohort.csv',dtype={'ImageID':str})
    tab=pd.read_csv(OUT/'policy_counts.csv')
    stats=json.loads((OUT/'test_results.json').read_text())
    sources=json.loads((OUT/'cohort_counts.json').read_text())
    assert len(cohort)==sources['kept'] and cohort.ImageID.is_unique and cohort.crop_sha256.is_unique
    assert cohort.ordering.tolist()==sorted(cohort.ordering)
    target={k:i for i,k in enumerate(zip(cohort.ImageID,cohort.LabelName))}
    votes=[set() for _ in range(len(cohort))]
    with (CACHE/'human_test.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            i=target.get((row['ImageID'],row['LabelName']))
            if i is not None:
                votes[i].add(int(float(row['Confidence'])))
    truth=np.array([next(iter(s)) if len(s)==1 else -1 for s in votes])
    assert np.array_equal(d['labels'],truth)
    good=truth==1
    valid=truth>=0
    outcomes=[]; wide=[]; sample=[]
    for seed in [17,29,43]:
        estimates={}
        est_audit=np.sort(np.random.default_rng(seed).choice(len(cohort),round(.005*len(cohort)),replace=False))
        for method in ['gain','uncertain']:
            out=d[f'{method}_{seed}_out']
            sel=d[f'{method}_{seed}_used']; act=d[f'{method}_{seed}_act']
            assert sel.sum()==round(.1*len(cohort)) and (act>=2).sum()==round(.05*len(cohort))
            assert np.array_equal(np.flatnonzero(act==2),est_audit) and sel[est_audit].all()
            assert np.array_equal(out[(act>=2)&valid],truth[(act>=2)&valid])
            rows=tab[(tab.seed==seed)&(tab.policy==method)].iloc[0]
            assert ((truth==0)&(out==0)).sum()==rows.fixed and (good&(out==0)).sum()==rows.harmed
            estimates[method]=np.asarray(out==truth,dtype=int)
            wide.append(sel)
        delta=estimates['gain']-estimates['uncertain']
        outcomes.append(delta)
        sample.append({'seed':seed,'different_final_verdicts':int(np.count_nonzero(delta))})
    got_wide=np.any(wide,axis=0)
    assert np.array_equal(np.isfinite(d['observed_wide_features']).all(1),got_wide)
    assert stats['cnn_wide_unique']==int(got_wide.sum())
    vec=np.mean(outcomes,axis=0)
    results={'net':bootstrap_pair(vec*valid,valid),'harm':bootstrap_pair(-vec*good,good)}
    for k in results: assert np.allclose(results[k],stats['conditional_95'][k],atol=1e-8)
    (OUT/'verification.json').write_text(json.dumps(dict(verified_utc=datetime.now(timezone.utc).isoformat(),
        paid_masks_and_tag_verdicts_match=True,independent_paired_intervals=results,by_seed=sample),indent=2)+'\n')
    write_report(stats,sources,tab,sample)
    print('Verified original verdicts, reference and model budgets, point estimates and intervals.',flush=True)

if __name__=='__main__': main()
