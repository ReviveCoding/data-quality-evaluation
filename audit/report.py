"""Render the evaluation from the measured counts, paired predictions and costs."""
import json
import numpy as np
import pandas as pd
from images import ROOT,OUT
def aggregate(glob):return pd.concat([pd.read_csv(p) for p in sorted(OUT.glob(glob))],ignore_index=True)
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def fmt(x):return f'{x:,.2f}'
def pct(x):return f'{x*100:.2f}%'
def pp(x):return f'{x:+.2f}'
def main():
    policy=aggregate('policy_*.csv');base=policy.groupby(['n','variant','budget','method']).mean(numeric_only=True)
    def pol(n,v,b,m):return base.loc[(n,v,b,m)]
    ci=aggregate('ci_*.csv').set_index(['n','variant','comparator'])
    dci=pd.read_csv(OUT/'downstream_paired_ci.csv').set_index(['n','backbone','comparator'])
    readouts=pd.concat([aggregate('downstream_r18_*.csv'),aggregate('downstream_wide_*.csv')])
    full=aggregate('finetune_*.csv')
    sensitive=pd.read_csv(OUT/'sensitivity.csv').groupby(['n','variant','budget','method']).mean(numeric_only=True)
    variants=[(100,'noisy_label','CIFAR-100N fine'),(10,'random_label1','CIFAR-10N random 1'),(10,'random_label2','CIFAR-10N random 2'),(10,'random_label3','CIFAR-10N random 3'),(10,'aggre_label','CIFAR-10N aggregate'),(10,'worse_label','CIFAR-10N worst')]
    prim=variants[:2];a=pol(100,'noisy_label',.05,'joint')
    k=ci.loc[(100,'noisy_label','aum_full_budget')];t=ci.loc[(100,'noisy_label','two_stage')]
    paragraphs=['# Data Quality Audit & Curation 실험 평가',
    '2026년 11월 20일 | CIFAR-100N, CIFAR-10N, Salesforce APIGen-MT-5k, xLAM 60K',
    '## 결과 판단',
    f'CIFAR-100N에서 기준 라벨을 5% 조회했을 때, 세 상태 모델은 원래 라벨 1,000개당 오류를 {fmt(a.net_per_1000)}건 줄였다. AUM 순위로 같은 예산 전부를 검수에 쓴 방법보다 {fmt(k.delta_per_1000)}건 많았다(95% 짝지은 구간 {fmt(k.lo)}~{fmt(k.hi)}). 같은 진단 정보와 검수 라벨을 사용한 2단계 모델과의 차이는 {fmt(t.delta_per_1000)}건이었다(95% 구간 {fmt(t.lo)}~{fmt(t.hi)}). 자동 수정과 검수를 함께 쓰는 정책의 효용은 측정됐지만, 세 상태 확률을 한 번에 적합하는 방식의 고유한 우위는 확인되지 않았다.',
    f'전체 ResNet-18을 같은 조건에서 2에포크 미세조정했을 때 정제 전 대비 테스트 정확도 변화는 CIFAR-100N {pp(dci.loc[(100,"end_to_end_r18","raw"),"delta_accuracy_pp"])}pp, CIFAR-10N random 1 {pp(dci.loc[(10,"end_to_end_r18","raw"),"delta_accuracy_pp"])}pp였다. 비교는 각각 한 학습 시드에 해당한다. CIFAR-10N의 이미 합의도가 높은 aggregate 주석에서는 AUM 검수만 수행했을 때 라벨 오류가 더 많이 줄어, 주석 조건별로 자동 수정의 편익이 달랐다.',
    '## 1. 비교 조건',
    f'중복 이미지 제거 후 CIFAR-100N 학습 49,986장·테스트 9,988장, CIFAR-10N 학습 50,000장·테스트 10,000장을 사용했다. 이미지 실험에서 예산과 시드를 포함한 정책 비교 {len(policy):,}행, 고정 특징 분류기 적합 {len(readouts):,}회, ResNet-18 전체 미세조정 {len(full)}회를 기록했다. 같은 입력과 라벨로 반복되는 비교 조건도 포함한 실행 건수다.',
    'CIFAR-100N의 주 실험과 CIFAR-10N의 독립 확인을 수행했다. CIFAR-10N의 주 조건은 random 1이고 나머지 네 주석 집합은 민감도 분석에 사용했다. 각 조건에서 검수 예산 1%, 2%, 5%, 10%와 무작위 표본 시드 17, 29, 43을 교차했다. 검수는 공개 기준 라벨을 한 번 조회하는 오프라인 모의 검수다.',
    '세 상태는 기존 라벨이 맞음, 다른 후보가 맞음, 둘 다 틀림이다. 이미지가 포함되지 않은 학습 폴드에서 얻은 진단값으로 후보를 정했다. 감사 표본 250건에서 세 상태의 확률을 학습하고, 남은 예산으로 기존 라벨과 후보 중 더 유망한 것을 택해도 틀릴 가능성이 큰 예시를 먼저 검수했다. 2단계 기준선은 같은 250건과 같은 입력으로 기존 라벨 오류 확률과 오류인 경우 후보가 맞을 조건부 확률을 따로 학습했다.',
    '두 학습 정책의 250건은 전체 예산에 포함되며 해당 라벨을 실제로 교체한다. 아래 AUM, Confident Learning, 고손실, 불확실성, 무작위 검수는 예산 전부를 순위 기반 검수에 쓸 수 있다. 자동 수정 한 건은 기준 라벨 조회를 소모하지 않는다. 모델 학습 비용과 사람의 실제 검수 시간은 따로 금액화하지 않았다.',
    '## 2. 고정 예산에서의 라벨 품질',
    '분모는 전체 고유 학습 이미지다. 순수정 건수는 이전에 틀렸다가 맞아진 수에서 이전에 맞았다가 틀려진 수를 뺀 값이다. 아래는 검수 예산 5%, 감사 표본 3회 평균이다.',
    table(['주석 조건','원래 오류율','정제 후 오류율','세 상태 순수정/1,000','2단계','AUM 검수','고손실 검수','CL 검수'],[[label,pct(pol(n,v,.05,'raw').residual_rate),pct(pol(n,v,.05,'joint').residual_rate)]+[fmt(pol(n,v,.05,m).net_per_1000) for m in ('joint','two_stage','aum_full_budget','high_loss_full_budget','cl_full_budget')] for n,v,label in variants]),
    f'CIFAR-10N에서는 주석 품질에 따라 방법의 순위가 바뀌었다. 여러 사람의 주석을 합친 aggregate 조건에서는 AUM 검수({pol(10,"aggre_label",.05,"aum_full_budget").net_per_1000:.2f}건)가 세 상태 정책({pol(10,"aggre_label",.05,"joint").net_per_1000:.2f}건)보다 더 많은 오류를 줄였다. 가장 오류가 많은 worst 조건에서는 세 상태 {pol(10,"worse_label",.05,"joint").net_per_1000:.2f}건, AUM {pol(10,"worse_label",.05,"aum_full_budget").net_per_1000:.2f}건이었다. 동일한 오류 비용과 검수 비율이라도 자동 수정을 켜는 편이 유리한 조건이 달라진다.',
    '각 셀은 해당 조건의 실측치다. CIFAR-10N의 다섯 행은 같은 이미지에 서로 다른 주석을 붙인 평가다. 원래 오류율과 후보의 품질이 다른 조건 간 차이를 모델의 일반화 효과로 합산하지 않았다.',
    '### 검수 예산 곡선',
    table(['조건','방법','1%','2%','5%','10%'],[[label,disp]+[fmt(pol(n,v,b,m).net_per_1000) for b in (.01,.02,.05,.10)] for n,v,label in prim for m,disp in [('joint','세 상태'),('two_stage','2단계'),('aum_full_budget','AUM 검수'),('random_full_budget','무작위 검수')]]),
    '### 자동 수정이 만든 오류와 선택 효과',
    table(['조건','동작 또는 비교법','순수정/1,000','자동 수정 수','자동으로 고친 수','새로 만든 오류','검수 적중률'],[[label,disp,fmt(z.net_per_1000),f'{z.auto_n:,.1f}',f'{z.auto_fixed:,.1f}',f'{z.injected:,.1f}',pct(z.review_yield) if np.isfinite(z.review_yield) else '해당 없음'] for n,v,label in prim for m,disp in [('joint','세 상태 전체'),('two_stage','2단계 전체'),('joint_review_only','같은 순위로 검수만'),('aum_joint_action','AUM 순위 + 같은 자동 수정'),('joint_auto_only','초기 감사 + 자동 수정'),('untrained_posterior','원시 OOF 확률로 결정')] for z in [pol(n,v,.05,m)]]),
    f'CIFAR-100N에서 자동 수정만 놓고 보면 {a.auto_n:,.1f}건 중 {a.auto_fixed:,.1f}건을 고쳤으며, 원래 맞던 라벨 {a.auto_injected:,.1f}건을 손상시켰다. 나머지 자동 수정은 틀린 라벨을 다른 틀린 라벨로 바꾼 경우다. 전체 순수정에는 초기 감사와 추가 검수에서 고쳐진 라벨도 포함한다. 원래 맞던 어려운 사례(관측 라벨 확률 하위 20%)에서 발생한 신규 오류는 평균 {a.hard_correct_harmed:,.1f}건이었다.',
    '## 3. 정제 후 분류 모델 정확도',
    '표의 정확도는 훈련 이미지와 픽셀 해시가 겹치지 않는 고유 테스트 이미지에서 측정했다. 고정 특징 실험은 ImageNet 특징을 공유하고 정제한 라벨별로 분류기를 다시 적합했다. 전체 미세조정은 사전학습한 표준 ResNet-18의 모든 파라미터를 동일한 순서·초깃값·증강 조건에서 2에포크씩 업데이트했다. 검수 예산은 5%다.']
    drows=[]
    for n,v,label in prim:
        for kind,desc in [('r18','ResNet-18 고정 특징'),('wide','Wide-ResNet-50-2 고정 특징'),('end_to_end_r18','ResNet-18 전체 미세조정')]:
            dataset=full[(full.n==n)] if kind=='end_to_end_r18' else readouts[(readouts.n==n)&(readouts.variant==v)&(readouts.backbone==kind)]
            def acc(key):return dataset.loc[dataset.key.eq('raw') if key=='raw' else dataset.key.str.match('^'+key+r'__\d+_5$'),'accuracy'].mean()
            effect=dci.loc[(n,kind,'raw')];tw=dci.loc[(n,kind,'two_stage')]
            drows.append([label,desc,pct(acc('raw')),pct(acc('joint')),pct(acc('two_stage')),pct(acc('cl_full_budget')),f'{pp(effect.delta_accuracy_pp)} [{pp(effect.lo)}, {pp(effect.hi)}]',f'{pp(tw.delta_accuracy_pp)} [{pp(tw.lo)}, {pp(tw.hi)}]'])
    paragraphs +=[table(['조건','학습','원래 라벨','세 상태','2단계','CL','원래 대비 pp [95%]','2단계 대비 pp [95%]'],drows)]
    check_rows=[]
    for n,v,label in prim:
        for k in ('r18','wide'):
            frame=readouts[(readouts.n==n)&(readouts.variant==v)&(readouts.backbone==k)]
            def mean_acc(name):return frame[frame.key.str.match('^'+name+r'__\d+_5$')].accuracy.mean()
            check_rows.append([label,'ResNet-18' if k=='r18' else 'Wide-ResNet-50-2']+[pct(mean_acc(m)) for m in ('joint','aum_full_budget','high_loss_full_budget','uncertainty_full_budget','random_full_budget','untrained_posterior')])
    paragraphs+=['같은 특징과 같은 학습 예산으로 전체 검수 예산을 각 기준선에 배정한 결과도 비교했다.',
    table(['조건','고정 특징','세 상태','AUM','고손실','불확실성','무작위','원시 확률 자동 결정'],check_rows)]
    for n,v,label in prim:
        e1=dci.loc[(n,'r18','raw')];e2=dci.loc[(n,'wide','raw')]
        phrase=('두 구간 모두 0을 포함했다.' if e1.lo<=0<=e1.hi and e2.lo<=0<=e2.hi else ('두 구간 모두 0보다 컸다.' if e1.lo>0 and e2.lo>0 else '두 구간은 표에 제시했다.'))
        paragraphs.append(f'{label}에서 고정 특징을 사용한 정확도 변화는 ResNet-18 {pp(e1.delta_accuracy_pp)}pp, Wide-ResNet {pp(e2.delta_accuracy_pp)}pp였다. {phrase}')
    for n,v,label in prim:
        k=dci.loc[(n,'end_to_end_r18','raw')]
        t=dci.loc[(n,'end_to_end_r18','two_stage')]
        paragraphs.append(f'{label} 전체 미세조정에서 원래 라벨 대비 변화는 {pp(k.delta_accuracy_pp)}pp, 2단계 대비 변화는 {pp(t.delta_accuracy_pp)}pp였다. 전체 미세조정 구간은 한 학습 시드에서 같은 테스트 이미지를 재표집한 값이다.')
    paragraphs+=['검수 표본 3회에 걸친 고정 특징 재학습과 달리, 전체 미세조정은 감사 시드 17과 학습 시드 914의 한 쌍을 사용했다. 짧은 학습 일정에서 얻은 정확도이며, 모델 수렴 성능이나 학습 시드 간 변동을 나타내지 않는다. 재학습한 모든 조건과 절대 적중 건수는 결과 CSV에 있다.',
    '## 4. 오수정 비용과 데이터셋 전이',
    '추가 분석에서는 원래 맞던 라벨을 손상시키는 비용을 기존 오류 하나를 고치는 가치의 1배, 2배, 4배로 두었다. CIFAR-100N에서 적합한 정책을 CIFAR-10N에 고정 적용한 실험은 원본 데이터 250건의 감사 비용을 포함하고 나머지만 대상 데이터 검수에 썼다.',
    table(['조건','실험','순수정/1,000','신규 오류','잔여 오류율'],[[label,disp,fmt(z.net_per_1000),f'{z.injected:,.1f}',pct(z.residual_rate)] for n,v,label in prim for method,disp in ([('joint_penalty_1','오수정 비용 1배'),('joint_penalty_2','오수정 비용 2배'),('joint_penalty_4','오수정 비용 4배')]+([('frozen_cifar100_policy','CIFAR-100N에서 고정 전이')] if n==10 else [])) for z in [sensitive.loc[(n,v,.05,method)]]]),
    '비용을 높이면 검수 우선순위도 다시 계산한다. 1배 경로는 주 분석과 같은 정책이다. 비용을 바꾼 경우는 신규 오류를 더 비싸게 여기는 현장의 선택을 보여주는 민감도 분석이다.']
    allocation=pd.read_csv(OUT/'audit_allocation.csv').groupby(['n','fit_audits']).net_per_1000.mean()
    paragraphs += ['### 같은 총예산에서 감사와 검수에 얼마를 나눌 것인가',
    table(['조건','감사 50건','100건','250건','500건','1,000건'],[[label]+[fmt(allocation.loc[n,c]) for c in (50,100,250,500,1000)] for n,v,label in prim]),
    '표의 값은 1,000개당 순수정이다. 이 추가 실험은 각 시드에서 하나의 무작위 순열을 만든 뒤 앞부분을 차례로 늘려 감사 표본을 중첩시켰다. 주 분석과 250건의 추출 방식이 달라 같은 표본 수에서도 평균이 다를 수 있다.']
    cl=pd.read_csv(OUT/'class_slices_100_noisy_label.csv').query('method=="joint"')
    worst=cl.nsmallest(3,'net_per_1000');best=cl.nlargest(3,'net_per_1000')
    cal=aggregate('calibration_*.csv');cal=cal[(cal.n==100)].groupby('method').mean(numeric_only=True)
    paragraphs+=['### 어떤 예시에서 차이가 났나',
    'CIFAR-100N에서 시드 17을 고정했을 때 순수정이 컸던 클래스는 '+', '.join(f'{r.class_name} ({fmt(r.net_per_1000)})' for _,r in best.iterrows())+'였고, 작았던 클래스는 '+', '.join(f'{r.class_name} ({fmt(r.net_per_1000)})' for _,r in worst.iterrows())+'였다. 괄호는 해당 클래스 이미지 1,000개당 순수정이다. 클래스별 결과는 탐색적이며 표본 수와 함께 기록했다.',
    f'감사에 사용하지 않은 CIFAR-100N 이미지의 다중분류 Brier 점수는 세 상태 {cal.loc["joint","brier"]:.4f}, 2단계 {cal.loc["two_stage","brier"]:.4f}였다. 각 조건의 로그 손실과 10구간 top-label ECE도 기록했다.',
    '## 5. 함수 호출 데이터에서의 검증']
    ap=pd.read_csv(OUT/'apigen_mt_policy.csv');ap=ap[ap.budget==.05].groupby('method').mean(numeric_only=True)
    ai=json.loads((OUT/'apigen_mt_integrity.json').read_text())
    paragraphs +=[f'Salesforce APIGen-MT-5k의 {ai["dialogues"]:,}개 대화에서 서로 다른 첫 사용자 요청별로 적격 함수 호출 한 개씩, 총 {ai["eligible_unique_first_prompts"]:,}개를 선정했다. 원래 도구 명칭을 기준으로 {ai["controlled_corruptions"]:,}건에 문자 삭제, 비슷한 스키마의 도구로 교체, 다른 유효 도구로 교체 중 하나를 주입했다. 인수와 앞선 사용자 요청은 유지했다.',
    table(['방법','순수정/1,000','자동 수정으로 고친 수','새 오류','잔여 오류율'],[[disp,fmt(z.net_per_1000),f'{z.auto_fixed:,.1f}',f'{z.injected:,.1f}',pct(z.residual_rate)] for method,disp in [('raw','원래 관측'),('joint','세 상태'),('two_stage','2단계'),('uncertainty_full_budget','불확실성 검수'),('random_full_budget','무작위 검수')] for z in [ap.loc[method]]]),
    '함수 호출 결과는 주입한 도구 이름 오류의 복구 실험이다. 정책을 이 데이터의 감사 표본으로 다시 적합했고, 도구 스키마와 관측 이름을 이용해 후보를 생성했다. 사용자 의도 자체, 인수 값의 의미, 실제 도구 실행 성공 여부, LLM 재학습 정확도는 평가 대상에서 제외했다.',
    ]
    xi=json.loads((OUT/'xlam_60k_integrity.json').read_text())
    xx=pd.read_csv(OUT/'xlam_60k_policy.csv')
    xx=xx[xx.budget==.05].groupby(['cohort','method']).mean(numeric_only=True)
    qi=pd.read_csv(OUT/'xlam_60k_paired_ci.csv').set_index(['cohort','comparator'])
    direct=pd.read_csv(OUT/'xlam_60k_untrained_scores.csv').query('budget==0.05').set_index('cohort')
    xa=xx.loc['three_plus','joint'];xc=qi.loc['three_plus','two_stage']
    paragraphs += ['### 단일 턴 xLAM 60K 검증',
    f'공식 파일의 60,000개 요청과 참조 함수 호출 {xi["source_calls"]:,}개를 모두 확인했다. 후보 도구 수에 따라 나눈 뒤, 각 집합에서 중복된 요청을 제거하고 요청마다 원래 호출 한 개를 고정했다. 5K와 같은 기준인 도구 3개 이상 집합에는 {xi["three_plus_evaluated"]:,}개가 남았다. 2개 집합은 {xi["two_evaluated"]:,}개였다. 두 집합에서 각각 검수 예산 4종과 시드 3개로 같은 정책들을 비교했다.',
    table(['대상 · 도구 수','고유 요청','주입 후 오류율','5% 검수 후 오류율','세 상태 순수정/1,000','2단계','불확실성 검수','무작위 검수'],[
        ['APIGen-MT 5K · 3개 이상',f'{int(ap.loc["raw","rows"]):,}',pct(ap.loc["raw","residual_rate"]),pct(ap.loc["joint","residual_rate"])]+[fmt(ap.loc[m,'net_per_1000']) for m in ('joint','two_stage','uncertainty_full_budget','random_full_budget')],
        *[[name,f'{int(xx.loc[(g,"raw"),"rows"]):,}',pct(xx.loc[(g,'raw'),'residual_rate']),pct(xx.loc[(g,'joint'),'residual_rate'])]+[fmt(xx.loc[(g,m),'net_per_1000']) for m in ('joint','two_stage','uncertainty_full_budget','random_full_budget')] for g,name in [('three_plus','xLAM 60K · 3개 이상'),('two','xLAM 60K · 2개')]]]),
    f'도구 3개 이상 조건에서 주입된 이름 오류는 {xi["three_plus_injected"]:,}건이다. 5% 예산 중 {int(xa.audit_queries):,}건으로 정책을 학습하고 {int(xa.review_queries):,}건을 추가 검수했다. 자동 수정이 평균 {xa.auto_fixed:,.1f}건을 고쳤고, 원래 맞던 이름 {xa.injected:,.1f}개를 틀리게 바꿨다. 2단계 모델과의 차이는 1,000건당 {xc.delta_net_per_1000:+.2f}건(95% 짝지은 요청 부트스트랩 구간 {xc.lower:+.2f}~{xc.upper:+.2f})이었다. 이 조건에서도 두 학습 방식의 차이는 작았다.',
    f'별도 비교로 스키마·문자열 점수를 그대로 사용해 유지·수정·검수를 선택했다. 이 방식은 같은 5% 예산을 모두 검수에 썼고, 3개 이상 집합에서 1,000개당 {direct.loc["three_plus","net_per_1000"]:.2f}건을 순수정했다. 이 비교는 검수 전용 기준선과 달리 자동 수정도 수행하므로, 학습을 통해 얻은 추가 효과를 구분할 수 있다.',
    f'도구가 한 개뿐인 고유 요청 {xi["one_evaluated"]:,}개에서는 다른 유효 도구로 바꾸는 오류를 만들 수 없어 문자 삭제만 따로 시험했다. 유일한 도구 이름을 복원하는 규칙으로 실제 주입한 {xi["one_changed_typos"]:,}건 중 {xi["one_schema_rule_fixed"]:,}건을 복구했다. 이 결과는 위 정책 성능에서 분리했다.',
    '두 데이터셋은 도구 구성과 요청 내용이 다르며 각 정책은 해당 데이터의 감사 표본으로 학습했다. 따라서 직접 비교 가능한 것은 같은 오류 주입 프로토콜에서의 복구 성능이다. 자연 발생 오류율이나 학습된 모델의 교차 데이터셋 전이 성능은 이 실험에서 측정하지 않았다.',
    '## 6. 검증 범위',
    '공식 CIFAR 압축 파일의 체크섬과 학습 이미지 50,000장 각각의 기준 라벨 정렬을 두 데이터셋에서 검증했다. 테스트 시 CIFAR-100은 9,988장, CIFAR-10은 10,000장의 고유·비중복 이미지를 사용했다. 모든 이미지-폴드 중복 여부, 예산 상한, 수정 전후 오류 수 항등식과 테스트 정확도 분모를 다시 계산했다.',
    '라벨 평가의 95% 구간은 고유 이미지별 짝지은 차이에 대해 4,000회 재표집한 값이다. 검수 결과는 공개 기준 라벨에 대한 일치도이며, 실제 평가자의 오류나 모호한 정답은 반영하지 않는다. 이미지의 근접 중복과 외부 ImageNet 사전학습 데이터와의 중복도 검증하지 않았다. 탐색 비교 전체에 대한 다중검정 보정은 적용하지 않았다.',
    '## 재현 자료와 출처',
    '재현 패키지에서 README.md는 실행법과 참고문헌, results/는 시드·예산·방법별 수치, cache/는 계산한 진단값과 테스트 예측을 제공한다. 기본 운영점의 이미지별 유지·자동 수정·감사·검수 기록과 클래스별 결과도 포함했다.',
    'CIFAR-N 원본 주석과 출판 논문. [UCSC-REAL](https://github.com/UCSC-REAL/cifar-10-100n) · [ICLR 2022](https://openreview.net/forum?id=TBWA6PLJZQm)',
    '비교 방법. [Confident Learning](https://docs.cleanlab.ai/stable/cleanlab/filter.html) · [AUM, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c6102b3727b2a7d8b1bb6981147081ef-Abstract.html)',
    '함수 호출 데이터. [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) · [xLAM 60K](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)']
    (ROOT/'Evaluation_KO.md').write_text('\n\n'.join(paragraphs)+'\n')
if __name__=='__main__':main()
