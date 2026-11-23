"""Render the supplemental results with current calibration coverage of the original training grid."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from exchange_calibration import run as calibrate
from exchange_common import OUT, LOCK, check_protocol

ET=ZoneInfo('America/New_York')


def stamp(iso):
    return datetime.fromisoformat(iso).astimezone(ET).strftime('%Y-%m-%d %H:%M:%S %Z')


def render():
    check_protocol()
    cal_count=calibrate()
    audit=pd.read_csv(OUT/'exchange_counts.csv').query('cohort=="new"')
    paired=pd.read_csv(OUT/'exchange_contrasts.csv').query('cohort=="new"')
    rare=pd.read_csv(OUT/'rare_power.csv').set_index(['dataset','audit_design'])
    rc=pd.read_csv(OUT/'rare_contrasts.csv').set_index('dataset')
    rr=pd.read_csv(OUT/'rare_counts.csv').groupby(['dataset','audit_design']).mean(numeric_only=True)
    temp=pd.read_csv(OUT/'temperature_results.csv')
    tools=pd.read_csv(OUT/'tool_guard_totals.csv').query('cohort=="fresh"').set_index('arm')
    probe=pd.read_csv(OUT/'probe_results.csv')
    po=pd.read_csv(OUT/'probe_contrasts.csv')
    verification=json.loads((OUT/'verification.json').read_text())
    supplemental=json.loads((OUT/'probe_lock.json').read_text())
    lines=[
        '## 9. 같은 예산에서 모델 호출을 교환한 후속 실험',
        '',
        f"본 설계는 {stamp(LOCK['locked_utc'])}에 고정했다. 독립 분류 보조 분석은 라벨 실험을 시작한 뒤 "
        f"{stamp(supplemental['locked_utc'])}에 별도로 확정했다. 기존에 결과를 본 시드 세 개와 새 감사 시드 여덟 개를 분리했다. "
        '아래의 주 비교는 새 시드 여덟 개로 집계했다. 같은 CIFAR 이미지로 감사 표본을 바꿔 반복한 실험이다.',
        '',
        '사람 검수율은 5%, Wide-ResNet 호출률은 10%다. 기준선은 초기 감사에서 추정한 사람 검수 가치를 기준으로 호출을 배정한다. '
        '개별 이득 교환은 이 순위의 경계 안팎에서 이미지를 한 쌍씩 맞바꾼다. 검수 재배정 교환은 '
        '같은 후보와 학습기를 사용하되 사람 검수 자리를 얻거나 잃는 행까지 포함해 학습 표적을 계산한다. '
        '훼손 비용은 이전 개발 결과에서 CIFAR-10N 2, CIFAR-100N 1로 고정했다. 최종 순수정에서는 고친 오류와 새로 훼손한 정답을 같은 단위로 센다.',
        '',
        '| 데이터 | 배정 방식 | 평균 교환 수 | 평균 수정 / 훼손 | 순수정 / 1,000장 | 원래 정답 1,000장당 훼손 |',
        '|---|---|---:|---:|---:|---:|']
    aliases={'A':'불확실도 기준선','B':'개별 이득 교환','C':'검수 재배정 교환','G':'전체 순위 학습형'}
    for n in (10,100):
        for name,label in aliases.items():
            v=audit[(audit.classes==n)&(audit.arm==name)].mean(numeric_only=True)
            lines.append(f'| CIFAR-{n}N | {label} | {v.exchanges:,.1f} | {v.fixed:,.1f} / {v.harmed:,.1f} | {v.net:.2f} | {v.damage:.2f} |')
    lines+=['','교환 수는 기준선이 구매한 집합에서 빠져나가고 새로 들어온 이미지 쌍의 수다. 전체 순위 학습형의 값도 같은 정의로 계산했다.',
            '','| 데이터 | 정책 차이 | 순수정 차이 [95% 구간] | 추가 훼손 [95% 구간] | 보정한 순수정 하한 / 손상 상한 |',
            '|---|---|---:|---:|---:|']
    for n in (10,100):
        for a,b in [('B','A'),('C','A'),('C','B')]:
            q=paired[(paired.classes==n)&(paired.left==a)&(paired.right==b)].iloc[0]
            lines.append(f'| CIFAR-{n}N | {aliases[a]} − {aliases[b]} | {q.net:+.3f} [{q.net_lo:+.3f}, {q.net_hi:+.3f}] | '
                         f'{q.harm:+.3f} [{q.harm_lo:+.3f}, {q.harm_hi:+.3f}] | {q.adjusted_net_lower:+.3f} / {q.adjusted_harm_upper:+.3f} |')
    lines+=['','실용 기준은 순수정 점추정 +2 이상, 보정한 순수정 하한 0 초과, 추가 훼손 상한 +1 이하다. '
            '중복 이미지 그룹과 감사 시드를 독립적으로 5,000회 교차 재표집했다. 두 데이터셋·세 비교·두 지표에 대한 보수적 경계에는 단측 0.05/12를 적용했다. '
            '두 교환 방식 모두 정답 보호 한도 안에 들었지만 순수정 개선 기준에 도달하지 못했다.',
            '',
            '검수 재배정 표적은 작은 학습 배치 약 50장에서 계산한 전체 효용이다. 운영 때 두 이미지의 가치는 같은 여섯 개 저비용 특징의 선형 차이로 예측한다. '
            '두 개 이상의 학습 폴드에서 양의 교환 사례가 있어야 기준선에서 벗어날 수 있다. 검수 재배정 방식은 CIFAR-10N에서 8개 시드 중 5개, CIFAR-100N에서 2개에서만 실제 교환했다. '
            '두 정책의 교환 수를 동일하게 맞춘 검수 재배정 대 개별 이득 차이는 1,000장당 +0.053과 +0.043건이었다. '
            '양수 조건을 풀고 최대 교환 수를 강제했을 때도 +0.020과 +0.058건이었다. 전체 순위를 바꾸는 학습형은 기준선보다 각각 3.77건과 0.53건 뒤졌다. '
            '이 결과가 지지하는 운영 선택은 강한 기준선을 유지하는 것이다. 더 큰 배치나 다른 사전 특징을 사용하는 교환의 효과는 이번 비교 범위를 벗어난다.',
            '',
            '새 시드에서 훼손 가중치를 1에서 2로 바꾼 불확실도 정책의 정답 손상은 CIFAR-10N에서 21.93→9.65건, CIFAR-100N에서 32.90→14.03건으로 줄었다. '
            '두 수치는 원래 정답 1,000장당 건수다. 전체 이미지 1,000장당 순수정은 각각 66.01→66.39건과 66.65→65.88건이었다. '
            '기존 후보에 추가 점수를 주는 요인 효과와 새 후보를 허용하는 요인 효과, 전파 끔·최근접·계층 갱신의 비검수 행 효과도 원래 장부에서 검산했다. '
            '검수 순위를 다시 계산한 기존 후보 점수 효과는 +3.00·+0.72건, 새 후보 제안은 −1.37·−3.39건이었다. 최근접 전파의 추가 순수정은 −33.14·−14.78건이었다.']
    replay=OUT/'control_replay.json'
    if replay.exists():
        replayed=json.loads(replay.read_text())
        total=sum(x['replayed'] for x in replayed.values())
        different=sum(x['different_rows'] for x in replayed.values())
        lines+=['',f'원래 정책 구현으로 요인 및 전파 실험을 별도 경로에서 다시 실행했다. {total:,}개 행에서 원래 보관한 출력과 달랐던 행은 {different:,}개였다.']
    lines+=['','### 9.1. 새 배정으로 만든 라벨의 독립 분류 결과','',
            '고정한 ResNet-18 특징 위에 선형 릿지 분류기를 적합했다. 두 개발 데이터셋과 새 감사 시드 여덟 개를 모두 사용했다. '
            f"원래 라벨을 포함해 {verification['probe_conditions']}개 조건을 채점했고 서로 다른 학습 라벨 집합 {verification['probe_distinct_training_label_sets']}개를 실제 적합했다. "
            '같은 라벨 집합의 출력층은 재사용했다. 테스트 정답을 대조하기 전에 모든 출력층의 가중치 해시와 평가 이미지별 예측을 저장했다.',
            '',
            '| 테스트 | 원래 라벨 | 불확실도 | 개별 이득 교환 | 검수 재배정 교환 | 검수 재배정 − 불확실도, %p [95% 구간] |',
            '|---|---:|---:|---:|---:|---:|']
    for split,title in [('cifar10','CIFAR-10'),('cifar100','CIFAR-100'),('cifar101','CIFAR-10.1 v6')]:
        sub=probe[probe.split==split]
        values=sub.groupby(sub.condition.map(lambda x:x.split('_')[-1])).accuracy.mean()
        pair=po[(po.split==split)&(po.left=='C')&(po.right=='A')].iloc[0]
        lines.append(f"| {title} | {values.raw:.2%} | {values.A:.2%} | {values.B:.2%} | {values.C:.2%} | {pair.delta_pp:+.3f} [{pair.low_pp:+.3f}, {pair.high_pp:+.3f}] |")
    lines+=['','이 표는 동결 특징의 보조 분류 결과다. 기초 모델까지 30에포크 미세조정한 기존 격자의 독립 테스트 결과는 6절과 다음 확률 보정 표에서 확인할 수 있다.',
            '','### 9.2. 희소 오류를 발견하는 초기 감사','',
            '저비용 모델에서 위험이 높은 상위 20%와 나머지 80%에 초기 감사 슬롯을 절반씩 배분하고, 적합 단계에서 관측 확률의 역수로 가중했다. '
            '두 방식은 총 검수·모델 예산과 훼손 가중치 2가 같다. 0건 확률은 실제 모집단의 오류 수를 사용한 비복원 추출 계산이고 검수 정책 적합과 별도로 검산했다.',
            '','| 자료 | 균등 → 층화, 초기 감사 오류 0건 확률 | 오류율 추정 RMSE, %p | 8개 시드에서 실제 평균 발견 수 | 최종 순수정 차이 / 1,000장 [95% 구간] |',
            '|---|---:|---:|---:|---:|']
    for name,title in [('cifar10h','CIFAR-10H'),('openimages','Open Images V7')]:
        u,v=rare.loc[(name,'uniform')],rare.loc[(name,'stratified')]
        h1,h2=rr.loc[(name,'uniform')],rr.loc[(name,'stratified')]
        row=rc.loc[name]
        lines.append(f'| {title} | {u.exact_zero:.2%} → {v.exact_zero:.2%} | {100*u.exact_rmse:.2f} → {100*v.exact_rmse:.2f} | '
                     f'{h1.initial_errors_found:.3f} → {h2.initial_errors_found:.3f} | {row.net:+.3f} [{row.net_lo:+.3f}, {row.net_hi:+.3f}] |')
    oi=json.loads((OUT/'rare_execution.json').read_text())['openimages']
    lines+=['','CIFAR-10H는 77개 오류 중 44개가, Open Images는 20개 중 16개가 상위 위험층에 있었다. '
            '네 표집 조건별로 5,000회도 모의 추출했다. 층화로 오류 발견 확률과 모집단 오류율 추정 RMSE가 개선됐지만 마지막 순수정 차이의 구간은 두 자료 모두 0을 포함했다. '
            '특히 Open Images 층화 감사에서는 실제 여덟 시드 모두 초기 오류 0건이었고 자동 삭제도 0건이었다. 균등 정책은 평균 5.5건을 고치고 9.75건을 훼손했다. '
            f"각 정책의 Wide-ResNet 예산은 200장이다. 모든 시드·정책을 합한 고유 구매 이미지는 {oi['requested_union']}장이고, "
            f"처음 이 분석을 실행할 때 기존에 점수가 없었던 {oi.get('new_wide_forwards_first_run',oi['new_wide_forwards_this_run'])}장을 CPU에서 추가 추론했다. "
            '사람 응답은 과거 공개된 참조를 예산 안에서 조회했다. 실제 신규 주석자의 시간과 비용은 측정하지 않았다.',
            '','### 9.3. 완료한 30에포크 분류기의 온도 보정','',
            f'집계 시점에 독립 점수를 사용할 수 있는 원래 격자의 {cal_count}개 모델을 보정했다. 기존 CIFAR 테스트의 고정 해시 약 20%에서만 온도 하나를 학습했다. '
            '나머지 약 80%와 별도 수집한 CIFAR-10.1은 온도 선택에 사용하지 않았다. 기존 실험에서 이 데이터셋의 과신을 관찰한 후 설계한 분석이다. '
            '아래 수치는 같은 정책의 채점 완료 모델에 대한 평균이다. NLL과 Brier는 작을수록 좋고, ECE는 동일 폭 15개 구간의 오차다.',
            '','| 평가 분할 | 원래 학습 라벨 정책 | 모델 수 | 정확도 | NLL, 전 → 후 | Brier, 전 → 후 | ECE, 전 → 후 |',
            '|---|---|---:|---:|---:|---:|---:|']
    arm_names={'raw':'원래 라벨','uncertain':'불확실도','gain':'예상 이득','v1':'v1 정제'}
    for (split,arm),part in temp.groupby(['split',temp.tag.map(lambda x:x.split('_')[1])]):
        v=part.mean(numeric_only=True)
        lines.append(f'| {split} | {arm_names[arm]} | {len(part)} | {v.accuracy:.2%} | {v.nll_raw:.3f} → {v.nll_scaled:.3f} | '
                     f'{v.brier_raw:.3f} → {v.brier_scaled:.3f} | {v.ece_raw:.2%} → {v.ece_scaled:.2%} |')
    lines+=['','각 이미지의 예측 클래스는 모두 보존됐다. 첫 불확실도 정제 모델에서 온도 3.56을 적용한 CIFAR-10.1 NLL의 짝 차이는 −1.309, '
            '95% 구간은 −1.447~−1.171이었다. 이 구간은 학습한 모델과 온도를 고정한 평가 이미지 그룹 기반 근사 구간이다.',
            '','### 9.4. 새로운 도구 호출에서의 보호 규칙','',
            '기존 600건을 재생하고 12개 계열에서 원문과 원천 레코드가 겹치지 않는 새 사례를 15개씩 구성했다. '
            '학습에는 평가 계열 전체와 평가 템플릿을 제외한 기존 사례만 썼다. 후보가 요청의 대상·수량·조회 또는 변경 의도와 일치하는지, 로컬에서 실행 가능한지 확인했다. '
            '보류는 실행률에서 제외하고 전체 정확도에서는 실패로 센다.',
            '','| 새 사례 180건 | 전체 정답 | 실행률 | 실행한 건의 정확도 | 원래 정상 호출을 잘못 실행 | 예상과 다른 최종 상태 |',
            '|---|---:|---:|---:|---:|---:|']
    for arm,label in [('learned','학습형'),('context_rule','문맥 규칙'),('verified_fallback','검증 실패 시 문맥 규칙'),('verified_abstain','검증 실패 시 보류')]:
        x=tools.loc[arm]
        lines.append(f'| {label} | {int(x.correct)}/{int(x.N)} ({x.accuracy_all:.2%}) | {x.coverage:.2%} | {x.accuracy_executed:.2%} | {int(x.unsafe_edit)} | {int(x.unexpected)} |')
    lines+=['','장보기 결제는 학습형 0/15에서 문맥 규칙으로 되돌리는 방식 12/15로 바뀌었다. 소매 주문 서비스에서는 12/15에서 2/15로 떨어졌다. '
            '두 계열의 결과가 반대 방향이므로 규칙을 전체 서비스에 일괄 적용할 근거는 약하다. 보류 방식의 실행한 건 정확도는 94.67%였으나 전체 정답은 142/180이었다. '
            '원래 정상이던 호출 14건도 보류했다. 모의 상태가 기대와 달랐던 건은 학습형과 보류 방식 모두 20건이었다. 실제 서비스에서 발생한 오류율로 해석할 수 없다.',
            '','### 9.5. 검산과 재현 범위','',
            f"이미지별 결정에서 전체 {verification['routing_budget_and_outcome_replays']}개 배정 실행과 {verification['rare_policy_runs']}개 희소 오류 실행의 예산·수정·훼손을 다시 집계했다. "
            '두 CIFAR-N의 새 시드 101에서 감사 이외의 추가 모델 점수와 미구매 참조를 바꿔 A·B·C를 다시 실행한 결과, 배정·검수·최종 라벨이 모두 일치했다. '
            f"그룹 ID를 직접 뽑는 별도 구현과 다른 난수로 2,000회 다시 계산한 주 비교 95% 구간 끝값의 최대 차이는 1,000장당 {verification['max_ci_endpoint_difference']:.3f}건이었다. "
            '원본 정제·보정 점수, 시드별 표, 포함확률, 모델별 온도, 이미지별 예측과 각 실험의 실행 코드는 ZIP에 있다.',
            '',
            '모든 추가 작업은 기존 Intel Xeon Platinum 8573C 작업공간 CPU에서 수행했다. 소프트웨어는 Linux x86-64, Python 3.12, PyTorch CPU, scikit-learn과 SciPy를 사용했다. '
            '기존 30에포크 격자와 병행한 경과시간은 장비 단독 처리량의 근거로 쓰지 않았다.']
    extra_results = OUT / 'posthoc_contrasts.csv'
    if extra_results.exists():
        extra = pd.read_csv(extra_results).set_index(['classes', 'left', 'right'])
        counts = pd.read_csv(OUT / 'posthoc_policy_counts.csv').groupby(['classes', 'policy']).mean(numeric_only=True)
        lines += [
            '', '### 9.6. 기존 시드별 결정으로 다시 비교한 두 가지 질문', '',
            'CIFAR 개발 자료에서 기존 비교 결과를 확인한 뒤, 이미 평가한 이미지와 감사 시드 여덟 개를 다시 사용했다. '
            '두 비교 모두 검수 5%와 추가 모델 호출 10%를 유지했다. 순수정은 전체 1,000장, 훼손은 원래 정답 1,000장당 건수다. '
            '구간은 이미지 그룹과 감사 시드를 5,000회 짝지어 재표집한 탐색적 95% 구간이다.',
            '', '| 데이터 | 비교 | 순수정 차이 [95% 구간] | 훼손 차이 [95% 구간] |',
            '|---|---|---:|---:|']
        for n in (10, 100):
            for left, right, label in [
                    ('weight_2', 'matched_weight_1', '벌점 2배 대 자동 수정 건수를 맞춘 기본 정책'),
                    ('review_reallocation', 'global_gain', '검수 재배정 교환 대 예상 이득 전체 순위')]:
                v = extra.loc[(n, left, right)]
                lines.append(f'| CIFAR-{n}N | {label} | {v.net:+.2f} [{v.net_lo:+.2f}, {v.net_hi:+.2f}] | '
                             f'{v.harm:+.2f} [{v.harm_lo:+.2f}, {v.harm_hi:+.2f}] |')
        lines += ['', '첫 비교는 시드별로 벌점 1 정책이 원래 선택한 검수·호출과 그때 이용할 수 있던 정보를 유지했다. '
                  '자동 수정 중 예측 이득이 높은 순서로 벌점 2 정책과 같은 건수만 남겼다. 정책별 검수·호출 건수는 같고 대상 이미지는 달라질 수 있다.']
        for n in (10, 100):
            unit = counts.loc[(n, 'weight_1')]
            matched = counts.loc[(n, 'matched_weight_1')]
            double = counts.loc[(n, 'weight_2')]
            original_drop = 100*(1 - double.harm_per_1000/unit.harm_per_1000)
            matched_drop = 100*(1 - double.harm_per_1000/matched.harm_per_1000)
            lines += ['', f'CIFAR-{n}N에서 벌점 1·2의 평균 자동 수정 건수는 {unit.automatic_edits:,.1f}건과 '
                      f'{double.automatic_edits:,.1f}건이었다. 벌점 2 정책의 훼손은 원래 벌점 1 정책보다 {original_drop:.1f}% 적었다. '
                      f'수정 건수를 맞춘 뒤에는 {matched.harm_per_1000:.2f}건과 {double.harm_per_1000:.2f}건으로, 차이는 {matched_drop:.1f}%였다.']
        lines += ['', '두 번째 비교의 기준은 전체 순위를 다시 학습한 방식이다. 불확실도 기준선에 대한 사전 비교는 9절 첫 표들에 따로 제시했다. '
                  '시드별 분모와 수정·훼손 건수는 posthoc_policy_counts.csv에, 차이와 구간은 posthoc_contrasts.csv에 기록했다.']
    return '\n'.join(lines)+'\n'
