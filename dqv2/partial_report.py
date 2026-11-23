"""Render section 9.9 from independently scored records at the capture time."""
import json
import pandas as pd
from partial_targets import OUT

NAMES={"hard":"기존 단일 라벨","drop":"동일 이미지의 손실 제외","teacher":"교사의 전체 확률","fixed":"고정 대안 3개",
       "set_one":"가변 집합, 포함 확률 1","adaptive":"가변 집합, 추정 포함 확률","apl_mae":"동일 집합의 평균 MAE",
       "size_route":"집합 크기 기반 호출","value_route":"예상 이득 기반 호출"}


def render(status,records,pairs):
    policy=pd.read_csv(OUT/"route_scores.csv")
    routing=pd.read_csv(OUT/"route_paired.csv")
    runs=pd.DataFrame(records)
    contrasts=pd.DataFrame(pairs)
    def line(*s): return "| "+" | ".join(map(str,s))+" |"
    def table(columns,rows):
        return [line(*columns),line(*["---"]*len(columns)),*[line(*r) for r in rows]]
    head=["### 9.9. 보완안 실행 결과","",f"독립 채점 시각은 {status['as_of']}이다. 9.7절과 9.8절은 설계 시점의 기록이다. 이 절은 그 뒤 실제 적합하고 예측을 저장한 조건을 집계한다.","",
        f"CIFAR-100N·10N 각 8개 감사 시드와 세 호출 정책에서 48개 결정 기록을 채점했다. 동결 특징 분류 조건은 {status['conditions']['frozen']}/{status['planned']['frozen']}개, 별도의 30에포크 후속 조건은 {status['conditions']['resnet30']}/{status['planned']['resnet30']}개다. 실제 개별 적합 수는 각각 {status['fits']['frozen']}개와 {status['fits']['resnet30']}개다. 같은 감사·초깃값에서 학습 표적, 집합, 가중치가 행마다 동일한 조건은 하나의 적합과 원본 예측을 공유한다. 원 설계 100개 모델의 진척도는 이 보고서 6절과 execution_status.json에 따로 집계했다.","",
        "#### 후보 집합과 추가 호출","",
        "불확실도 정책이 남긴 단일 교정, 모델 호출 및 검수 ID는 16개 데이터·감사 조합 모두 이전 결정 기록과 일치했다. 한 감사에서 균등하게 뽑은 250개 기준 라벨로 적합하고, 각 폴드의 보정에는 그 폴드의 응답을 사용하지 않았다. 아래 건수는 8개 감사의 결정을 합산해 같은 이미지가 반복될 수 있다. 실측 포함률과 예상 포함률의 분모는 집합을 실제 부여한 자동 교체 결정이다.",""]
    rows=[]
    for n,g in policy[policy.route=="uncertainty"].groupby("classes",sort=False):
        active=int(g.active.sum())
        rows.append([f"CIFAR-{n}N",f"{g.focal.sum():,}",f"{active:,}",f"{g.choice_4.sum():,}",
            f"{g.covered.sum():,}/{active:,} ({100*g.covered.sum()/active:.2f}%)" if active else "해당 없음",
            f"{100*(g.active*g.predicted).sum()/active:.2f}%" if active else "해당 없음",
            f"{(g.active*g.mean_set_size).sum()/active:.2f}" if active else "해당 없음",
            f"{int(g.choice_3.sum()):,}"])
    head+=table(["정제 표본","하위 25%","집합 부여","손실 보류","실측 포함","예상 포함","평균 집합 크기","기존 라벨만 제외"],rows)
    ref=policy[(policy.route=="uncertainty")&(policy.classes==100)]
    included=int(ref.active.sum())
    broad=int(ref.choice_3.sum())
    if included:
        head+=["",f"CIFAR-100N에서 집합을 부여한 {included:,}건 중 {broad:,}건({100*broad/included:.1f}%)은 100개 클래스 중 기존 라벨 하나만 제외했다. 나머지 후보가 99개여서 정답이 집합에 들어 있어도 어느 클래스를 학습해야 하는지에 대한 정보는 제한적이다. 2~3개로 좁힌 {included-broad:,}건은 여덟 시드 전체 학습 결정의 {100*(included-broad)/ref.N.sum():.3f}%였다. 이 경우 후보 포함률과 최종 분류 정확도를 따로 평가해야 한다."]
    small=policy[(policy.route=="uncertainty")&(policy.classes==10)]
    if small.active.sum():
        estimated=(small.predicted*small.active).sum()/small.active.sum()
        observed=small.covered.sum()/small.active.sum()
        head+=["",f"CIFAR-10N에서는 집합을 부여한 결정의 평균 추정 포함률이 {100*estimated:.2f}%, 관측 포함률이 {100*observed:.2f}%였다. 희소한 자동 교체 구간으로 옮기면서 포함 확률이 {100*(estimated-observed):.2f}%p 높게 추정됐다."]
    head+=["","사람 검수와 추가 모델 호출은 매 시드에서 전체 적격 행의 5%, 10%로 고정했다. 원래 맞던 라벨의 훼손은 원래 정답 1,000장, 순수정은 전체 1,000장이 분모다. 95% 구간은 감사 시드와 원본 이미지 그룹을 함께 복원추출했다. 양수인 훼손 차이는 원래 맞던 라벨을 더 많이 바꿨다는 뜻이다.",""]
    rows=[]
    for _,v in routing.iterrows():
        g=policy[(policy.classes==v.classes)&(policy.route==v.route)]
        rows.append([f"CIFAR-{v.classes}N",NAMES[v.route+"_route"],f"{g.swaps.mean():.1f}",f"{g.review_swaps.mean():.1f}",
            f"{v.net:+.2f} [{v.net_lo:+.2f}, {v.net_hi:+.2f}]",f"{v.harm:+.2f} [{v.harm_lo:+.2f}, {v.harm_hi:+.2f}]"])
    head+=table(["정제 표본","불확실도 대비 배정","교체한 호출/시드","바뀐 검수/시드","순수정 차이 [95%]","훼손 차이 [95%]"],rows)
    exploration=OUT/"purchased_diagnostics.json"
    if exploration.exists():
        x=json.loads(exploration.read_text())["results"]
        head+=["","무작위 탐색 호출에서 추가 의견의 실제 효용도 별도로 채점했다. 매 감사마다 초기 250장을 뺀 집단 중 475장을 균등 추출했다. 이때 실제로 구입한 추가 점수만 사용해 호출 전후 집합을 만들고, 나중에 공개 기준 정답으로 둘을 채점했다. 효용은 정답을 포함할 때 1 − log(집합 크기)/log(전체 클래스 수), 빠뜨리면 −2, 보류하면 0이다. 이 척도와 전체 단일 교정의 순수정은 서로 다른 질문에 답한다.",""]
        rows=[]
        for n,w in x.items():
            ex=w["random_exploration"];g=w["random_explore_gain"];c=w["focal_coverage"]
            rows.append([f"CIFAR-{n}N",f"{100*c['value']:.2f}% [{100*c['low']:.2f}, {100*c['high']:.2f}]",
                f"{sum(z['n'] for z in ex):,}",f"{sum(z['positive'] for z in ex):,} / {sum(z['negative'] for z in ex):,}",
                f"{g['value']:+.4f} [{g['low']:+.4f}, {g['high']:+.4f}]"])
        head+=table(["정제 표본","집합 부여 시 포함률 [95%]","무작위 탐색 결정","효용 개선 / 악화","호출당 평균 효용 변화 [95%]"],rows)
        head+=["","CIFAR-100N의 무작위 탐색에서는 양의 평균 효용을 관측했지만, 해당 효용으로 호출을 재배정한 정책의 단일 교정 순수정에서는 우위를 확인하지 못했다. 각 구매의 포함 확률, 점수 층·집합 종류별 포함률, 감사에 사용하지 않은 무작위 탐색 행의 전후 비교를 함께 보존했다."]
    head+=["","#### 분류 성능","",
        "동결 특징 실험은 ImageNet 사전학습 ResNet-18의 512차원 특징에서 학습 이미지만으로 계산한 64개 주성분을 사용했다. 각 처리에 같은 초기 가중치·배치 순서와 SGD 8에포크를 사용했다. 정답은 학습이 끝나 원시 예측이 저장된 후 읽었다. CIFAR-100은 9,988장, CIFAR-10은 10,000장, CIFAR-10.1 v6는 2,000장이다. 정확도는 해당 전체 테스트 이미지에서 계산했다. NLL은 CIFAR에서 이미지 그룹별 약 20%로 온도를 적합한 뒤 남은 이미지에서 측정했고, 10.1은 CIFAR-10에서 적합한 온도를 그대로 사용했다.",""]
    if len(runs):
        for kind,label in [("frozen","동결 특징"),("resnet30","전체 ResNet-18, 30에포크")]:
            part=runs[runs.kind==kind]
            if not len(part): continue
            head+=[f"##### {label}","","각 셀은 완료된 감사·최적화 조건의 평균이다. CIFAR-10.1은 CIFAR-10에서 학습한 조건만 채점했다.",""]
            rows=[]
            for arm in NAMES:
                row=[NAMES[arm]]
                for split in ("CIFAR-100","CIFAR-10","CIFAR-10.1"):
                    v=part[(part.arm==arm)&(part.split==split)]
                    row.append(f"{100*v.accuracy.mean():.3f}% · {v.nll_raw.mean():.4f} → {v.nll_scaled.mean():.4f} ({len(v)})" if len(v) else "대기")
                rows.append(row)
            head+=table(["학습 또는 호출 조건","CIFAR-100 정확도 · NLL 원시 → 보정 (조건 수)",
                         "CIFAR-10 정확도 · NLL 원시 → 보정 (조건 수)","CIFAR-10.1 정확도 · NLL 원시 → 보정 (조건 수)"],rows)
            head+=[""]
            if len(contrasts):
                rows=[]
                for _,v in contrasts[(contrasts.kind==kind)&(contrasts.left=="adaptive")&(contrasts.right=="drop")].iterrows():
                    rows.append([v.split,f"{v.diff_pp:+.3f}",f"[{v.lo:+.3f}, {v.hi:+.3f}]",f"{v.audits} × {v.opts}"])
                if rows:
                    head+=table(["가변 집합과 동일 이미지 손실 제외의 정확도 차이","%p","95% 구간, %p","감사 × 최적화 시드"],rows)
                    head+=[""]
    if len(contrasts):
        cf=contrasts[(contrasts.kind=="frozen")&(contrasts.split=="CIFAR-100")&(contrasts.left=="adaptive")]
        hard=cf[cf.right=="hard"]
        if len(hard):
            row=hard.iloc[0]
            head+=[f"CIFAR-100에서 가변 집합과 기존 단일 라벨의 동결 특징 정확도 차이는 {row.diff_pp:+.3f}%p [95% {row.lo:+.3f}, {row.hi:+.3f}]였다. 동일 이미지의 손실 제외와 직접 대조했을 때 후보 집합을 남기는 이점은 이번 동결 특징 실험에서 확인되지 않았다." if status["conditions"]["frozen"]==status["planned"]["frozen"] and len(cf[cf.right=="drop"]) and cf[cf.right=="drop"].iloc[0].lo<=0<=cf[cf.right=="drop"].iloc[0].hi else f"동결 특징에서 가변 집합과 단일 라벨 차이는 {row.diff_pp:+.3f}%p였다.",""]
    loss_file=OUT/"likelihood_paired.csv"
    if loss_file.exists() and loss_file.stat().st_size>1:
        losses=pd.read_csv(loss_file)
        show=losses[losses.right=="drop"]
        head+=["","가변 집합에서 동일 이미지 손실 제외를 뺀 NLL 차이를 같은 평가 이미지에서 짝지었다. 음수이면 가변 집합의 NLL이 더 낮다. 보정 NLL은 두 방법 각각 동일한 검증 분할로 온도를 적합한 결과다.",""]
        rows=[]
        for (kind,split),g in show.groupby(["kind","split"]):
            by_scale=g.set_index("scale")
            def fmt(key):
                v=by_scale.loc[key];return f"{v.delta:+.5f} [{v.lo:+.5f}, {v.hi:+.5f}]"
            rows.append(["동결 특징" if kind=="frozen" else "30에포크",split,f"{int(g.N.iloc[0]):,}",fmt("raw"),fmt("scaled")])
        head+=table(["조건","분할","평가 이미지","원시 NLL 차이 [95%]","보정 NLL 차이 [95%]"],rows)+[""]
    verdict=([v for v in pairs if v["kind"]=="resnet30" and v["classes"]==100 and v["left"]=="adaptive" and v["right"]=="drop"] or [{}])[0].get("decision")
    head+=["확정 주 비교는 CIFAR-100의 3개 감사와 2개 최적화 시드에서 같은 이미지의 손실 제외 대비 30에포크 정확도 차이가 +0.5%p 이상이고, 짝지은 95% 구간 하한이 0을 넘는지 본다. "+
           {"pass":"완성된 6쌍에서 기준을 충족했다.","fail":"완성된 6쌍에서 기준을 충족하지 못했다."}.get(verdict,"현재 확정 판정에 필요한 6쌍이 완성되지 않았다.")+
           " 동결 특징의 구간은 동일 최적화 시드에 조건부이며 두 데이터의 감사와 평가 이미지 그룹을 각각 짝지었다. 전체 신경망의 완전한 짝비교에는 감사·최적화·그룹 세 축을 사용한다. 부차 비교는 탐색적으로 해석한다.","",
        "#### 구현·환경과 해석 범위","",
        "원 설계의 주 평가는 ImageNet ReaL이다. 기존 20회의 캐시 없는 시간은 원래 두 호출 정책의 측정값이며 새 세 정책의 실행시간 지표로 전용할 수 없다. 후속 적합은 현재 작업공간 AMD EPYC 9V74 CPU, Linux x86-64, Python 3.12, PyTorch 2.7.1+cpu, NumPy 1.26.4에서 실행했다. CIFAR-N 공개 과거 기준 라벨을 예산에 맞춰 열었으며 신규 사람 주석을 수집하지 않았다. 학습 중단 대기는 적합 시간에서 제외했다.","",
        "강건 부분 라벨 대조군은 Lv 등의 APL 손실에 MAE를 적용한 RABS-MAE다. 같은 후보 집합의 개별 클래스 MAE를 평균했다. 재귀적으로 표본을 분리하는 전체 논문 알고리즘의 재현까지 포함하지 않는다. 호출 이득의 실제 정답 변화는 250개 감사 중 서로 분리한 그룹에서 추정했다. 무작위 탐색 호출은 실제로 구입한 추가 점수로 추정 확률의 변화를 계산했다. 이 표본의 미검수 정답까지 관측한 것으로 셈하지 않았다. 이번에 재사용한 CIFAR 집단의 결과는 별도의 새 모집단 검증과 분리해 해석한다. [후보별 평균 손실과 강건 부분 라벨 학습](https://ieeexplore.ieee.org/abstract/document/10122995)","",
        "원시 예측과 완료 기록, 예산 장부, 입력 재현 검산, 시드별 정확도·NLL·Brier·macro recall, 전 대조군의 짝지은 구간은 dqv2/results/partial_training에 있다. protocol.json과 SHA-256 고정 기록은 최초 모델 채점보다 앞선다."]
    verify=OUT/"independent_checks.json"
    if verify.exists():
        v=json.loads(verify.read_text())
        if v["fit_split_rows"]==len(records) and v["confidence_checks"]:
            worst=max(x["endpoint_difference_pp"] for x in v["confidence_checks"])
            head+=["",f"별도 구현으로 분류 조건·분할 {len(records)}행의 정답 수와 NLL을 확인했다. NLL 최대 절대 차이는 {v['max_nll_error']:.2g}였다. 손실과 보류 행의 기울기를 {v['scalar_losses_verified']}개 데이터·방법 조합에서 검산했다. 감사·이미지 그룹을 직접 뽑는 독립 난수 4,000회 검산에서 가변 집합 대 손실 제외의 95% 구간 끝점은 기본 5,000회 구현과 최대 {worst:.4f}%p 차이였다."]
            if v.get("likelihood_interval_checks"):
                worst_nll=max(c["endpoint_difference"] for c in v["likelihood_interval_checks"])
                head+=["",f"같은 독립 재표집으로 원시·보정 NLL 차이 구간도 검산했다. 끝점의 최대 절대 차이는 NLL {worst_nll:.6f}였다."]
    return "\n".join(head)+"\n"
