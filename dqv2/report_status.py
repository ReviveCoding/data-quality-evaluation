"""Produce the dated Korean report from frozen analysis and completed run records."""
from collections import OrderedDict
from datetime import datetime
import json
import pickle
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from training_queue import tasks

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
ROOT = BASE.parent
OUTPUT = ROOT / 'deliverables'
REPORT = OUTPUT / 'Data_Quality_Evaluation_v2_Results_KO.md'

def discard_tensor(*args):
    return None

class CheckpointMetadata(pickle.Unpickler):
    """Read epoch, RNG and optimizer metadata without allocating any tensor storage."""
    def persistent_load(self, reference):
        if reference[0] != 'storage':
            raise pickle.UnpicklingError('Unexpected checkpoint reference')
        return None

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        if (module == 'torch' and name in {'FloatStorage', 'LongStorage'}) or (
                module == 'torch._utils' and name == '_rebuild_tensor_v2'):
            return discard_tensor
        raise pickle.UnpicklingError(f'Unexpected checkpoint metadata type {module}.{name}')

def checkpoint_metadata(path):
    with ZipFile(path) as archive:
        entry, = (n for n in archive.namelist() if n.endswith('/data.pkl'))
        with archive.open(entry) as stream:
            return CheckpointMetadata(stream).load()

def training_status(checkpoint_dir=None):
    done = {p.stem: json.loads(p.read_text()) for p in (RESULTS / 'training').glob('*.json')}
    expected = {f'{n}_{arm}_{aud}_{seed}' for n, arm, aud, seed in tasks()}
    assert len(expected) == 100 and set(done) <= expected
    assert all(v['epochs'] == len(v['loss']) == 30 and (RESULTS/'training'/(tag+'.npz')).is_file()
               for tag, v in done.items())
    checkpoints = BASE/'cache'/'checkpoints' if checkpoint_dir is None else checkpoint_dir
    partial = {}
    for path in sorted(checkpoints.glob('*.pt')):
        tag = path.stem
        if path.name.endswith('.final.pt') or tag in done:
            continue
        try:
            state = checkpoint_metadata(path)
        except FileNotFoundError:
            if checkpoint_dir is None and (RESULTS/'training'/(tag+'.json')).exists():
                return training_status()
            raise
        assert tag in expected and state['opt']['state'] and state['rng']
        partial[tag] = len(state['loss'])
        assert 0 < partial[tag] <= 30
    return len(done), partial

def finished_test_summary(total):
    metrics_file = RESULTS / 'downstream_metrics.csv'
    if total == 0 or not metrics_file.exists():
        return ''
    m = pd.read_csv(metrics_file)
    from verify_downstream_scores import verify_metrics
    checked = verify_metrics(m)
    names = {'raw':'원래 라벨', 'v1':'v1 정제', 'uncertain':'불확실도 배정', 'gain':'예상 이득 배정'}
    lines=['']
    if total < 100:
        lines.extend(['아래 값은 30에포크를 마치고 예측 파일을 독립 채점한 조건의 평균이다. 학습 수는 각 행에 포함된 완료 모델 수다.', ''])
    lines.extend(['| 테스트 | 학습 라벨 | 학습 수 | 정확도 | 음의 로그우도 | 매크로 재현율 |',
           '|---|---|---:|---:|---:|---:|'])
    for (split, n, arm), g in m.groupby(['split','classes','arm']):
        label = 'CIFAR-10.1 v6' if split=='CIFAR-10.1' else f'CIFAR-{n}'
        lines.append(f'| {label} | {names[arm]} | {len(g)} | {g.accuracy.mean():.2%} | {g.nll.mean():.4f} | {g.macro_recall.mean():.2%} |')
    if total < 100:
        first = checked[checked.tag.isin(['10_raw_0_11', '100_raw_0_11'])]
        if len(first):
            entries=[]
            for row in first.itertuples(index=False):
                label='CIFAR-10.1 v6' if row.split=='CIFAR-10.1' else 'CIFAR-'+row.tag.split('_',1)[0]
                entries.append(f'{label} {row.correct:,}/{row.images:,}장({row.accuracy:.2%}, 95% 구간 {row.wilson_low:.2%}~{row.wilson_high:.2%})')
            lines.extend(['', '원래 라벨로 학습한 최적화 시드 11 기준선의 정답 수는 '+', '.join(entries)+'이었다. 구간은 학습한 모델을 고정한 이미지 단위 Wilson 구간이다. 학습 시드에 따른 변동은 별도 추정해야 한다.'])
    raw_pairs = RESULTS/'original_raw_paired_checks.csv'
    if raw_pairs.is_file():
        rows = pd.read_csv(raw_pairs)
        first = rows[(rows.audit==17)&(rows.opt==11)]
        if len(first):
            lines.extend(["", "각 테스트 분할에서 원본 라벨 기준선과 감사 시드 17의 정제 방법을 같은 최적화 시드 11에서 비교했다. 표의 95% 구간은 두 모델을 고정하고 동일한 테스트 이미지 그룹을 짝지어 5,000회 재표집한 값이다.", "",
                          "| 테스트 분할 | 정제 방법 | 정제만 정답 | 원본만 정답 | 정확도 차이 [95%], %p |",
                          "|---|---|---:|---:|---:|"])
            for r in first.itertuples(index=False):
                lines.append(f"| {r.split} | {names[r.policy]} | {r.policy_only:,} | {r.reference_only:,} | {r.delta_pp:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] |")
        verification = RESULTS/'original_raw_interval_verification.csv'
        if len(first) and verification.is_file():
            audit = pd.read_csv(verification)
            if set(zip(audit.split,audit.policy)) == set(zip(first.split,first.policy)):
                lines.append(f"별도 난수로 실제 이미지 그룹을 4,000회 직접 재표집해 {len(audit)}개 구간을 검산했다. 5,000회 집계와 구간 끝점의 최대 차이는 {audit.max_endpoint_difference_pp.max():.3f}%p였다.")
    active_seconds = []
    for marker in sorted((RESULTS/'training').glob('*.json')):
        active_seconds.append(json.loads(marker.read_text())['training_seconds'])
    if active_seconds:
        lines.extend(['', f'완료 모델의 30에포크 누적 학습 경과시간은 모델당 {min(active_seconds)/60:.1f}~{max(active_seconds)/60:.1f}분이었다. 각 완료 에포크에서 측정한 시간만 더했으며 병렬 모델의 시간은 서로 겹칠 수 있다. 11월 21일 미 동부시간 오전 6시 10분에는 두 정책의 체크포인트가 29에포크까지 저장된 채 실행 잠금이 풀려 있어 해당 지점에서 재개했다. 마지막 저장과 재개 사이 약 16분의 경과시간은 이 수치에 포함하지 않았다.'])
        lines.extend(['', '같은 날 CIFAR-100 예상 이득 배정(감사 시드 17, 최적화 시드 11)의 마지막 저장은 오전 11시 50분이었다. 오후 2시 51분 점검에서 큐와 해당 조건의 실행 잠금이 모두 풀려 있었다. 완료된 25에포크와 26번째 에포크 안의 저장 지점에서 재개했다. 두 관측 사이 약 3시간은 학습시간에 포함하지 않았다.'])
        lines.extend(['', 'CIFAR-100 v1 정제 조건(감사 시드 17, 최적화 시드 11)도 오후 3시 11분에 3번째 에포크의 일부를 저장했다. 오후 5시 42분에는 큐·채점기·해당 모델의 잠금이 모두 풀려 있어 저장 지점에서 재개했다. 그 사이 약 2시간 31분은 학습시간에서 제외했다.'])
        lines.extend(['', '이후 같은 v1 조건은 오후 5시 49분까지 7에포크를 마치고 8번째 에포크의 일부를 저장했다. 오후 8시 36분에 큐·채점기·모델의 잠금이 풀린 상태를 다시 확인하고 CPU에서 재개했다. 7에포크에 기록된 학습시간은 총 761초이며 두 점검 사이에 저장이 확인되지 않은 약 2시간 47분은 제외했다.'])
        lines.extend(['', '오후 8시 44분에 같은 조건의 11번째 에포크 일부가 저장됐고, 오후 11시 37분에는 실행 잠금이 풀려 있었다. 10개 완료 에포크의 누적 학습시간은 1,189.6초였다. 마지막 저장 이후 약 2시간 53분은 학습시간에 포함하지 않았다.'])
    interrupted = {}
    for log in (BASE/'logs').glob('downstream_*.log'):
        count = log.read_text(errors='replace').count('process exit -9')
        if count:
            interrupted[log.stem.removeprefix('downstream_')] = count
    if interrupted:
        lines.extend(['', f'11월 21일 오전 8시 26분 이후 다음 조건을 시작하는 동안 학습 프로세스가 강제 종료(SIGKILL)됐다. 집계 시점까지 {len(interrupted)}개 조건에서 {sum(interrupted.values())}건이 기록됐다. '
                      '당시 공용 임시 공간이 가득 찬 상태도 관측했으나 종료 원인은 확정할 수 없다. 작업공간의 디스크에 임시 파일을 두고 한 번에 모델 한 개, CPU 두 스레드로 재개했다. '
                      '실패한 시도에서 저장되지 않은 계산과 재시도 대기시간은 학습시간과 에포크 수에서 제외했다.'])
    restoration=RESULTS/'cpu_resume_20261122.json'
    if restoration.exists():
        event=json.loads(restoration.read_text())
        lines.extend(['', f"11월 22일 00:55 EST 보관본의 CIFAR-100 v1 조건은 12에포크와 다음 8/391배치였다. 02:18 EST 작업공간에서 기존 큐와 채점기의 실제 잠금이 풀려 있음을 확인해 같은 순서에서 재개했다. {event['current_cpu']} CPU에서 13번째 에포크가 저장됐고 누적 학습시간은 {event['first_epoch_cumulative_training_seconds_rounded']:.1f}초였다. 두 집계 시각 사이의 경과시간을 학습시간에 가산하지 않았다."])
    recovery_check = RESULTS/'structural_revision/batch_recovery_check.json'
    if recovery_check.is_file():
        proof = json.loads(recovery_check.read_text())
        lines.extend(['', f"에포크 안의 검산용 CIFAR-100 원본 {proof['actual_images']}장에서 네 배치 중 두 배치 후 중단하고 재개했다. 원래 연속 실행과 에포크 손실, "
                      f"모델 텐서 {proof['model_tensors_bitwise_equal']}개와 SGD 모멘텀 텐서 {proof['optimizer_tensors_bitwise_equal']}개가 비트 단위로 같았고 다음 난수 상태도 일치했다. "
                      '실제 복구에는 배치 순서와 누적 손실을 추가 저장하며 이 512장 검산은 30에포크 실험 수에서 제외했다.'])
    paired_file = RESULTS/'downstream_paired.csv'
    v1_comparison=RESULTS/'original_v1_paired_checks.csv'
    if v1_comparison.is_file():
        compared=pd.read_csv(v1_comparison)
        first=compared[(compared.classes==100)&(compared.audit==17)&(compared.opt==11)]
        if len(first):
            lines.extend(['','같은 CIFAR-100 이미지에서 v1 정제와 원 설계의 두 배정을 직접 비교했다. 아래는 감사 시드 17·최적화 시드 11 한 쌍에 조건부인 수치다. 95% 구간은 테스트 이미지 그룹을 짝지어 5,000회 재표집했다. 다른 완료 조합은 original_v1_paired_checks.csv에 있다.','','| v1 정제와 비교한 학습 라벨 | 정책 정답 / v1 정답 | 정책만 정답 / v1만 정답 | 정확도 차이 [95%], %p | 원시 NLL 차이 |','|---|---:|---:|---:|---:|'])
            for r in first.itertuples():
                lines.append(f'| {names[r.policy]} | {r.policy_correct:,} / {r.reference_correct:,} | {r.policy_only:,} / {r.reference_only:,} | {r.delta_pp:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] | {r.delta_nll:+.4f} |')
    if paired_file.exists():
        paired = pd.read_csv(paired_file)
        for row in paired[(paired.split=='CIFAR') & (paired.classes==100)].itertuples():
            lines.extend(['', f'CIFAR-100에서 감사·최적화 시드가 같은 {row.paired_fits}/15쌍을 비교했다. 예상 이득 배정에서 불확실도 배정을 뺀 정확도 차이는 {row.delta_pp:+.2f}%p였다. 완료 모델을 고정하고 같은 테스트 이미지를 함께 재표집한 95% 구간은 [{row.image_low:+.2f}, {row.image_high:+.2f}]%p다.'])
            if row.paired_fits==15:
                lines.append(f'감사 시드·최적화 시드·이미지를 함께 재표집한 95% 구간은 [{row.crossed_low:+.2f}, {row.crossed_high:+.2f}]%p다.')
        for row in paired[(paired.split=='CIFAR-10.1') & (paired.paired_fits<15)].itertuples():
            lines.extend(['', f'CIFAR-10.1 v6에서 현재 짝지을 수 있는 {row.paired_fits}개 학습 조건의 예상 이득 배정과 불확실도 배정 간 정확도 차이는 {row.delta_pp:+.2f}%p였다. 완료 모델을 고정하고 같은 이미지를 짝지어 재표집한 조건부 95% 구간은 [{row.image_low:+.2f}, {row.image_high:+.2f}]%p다. 계획된 전체 비교는 15쌍이다.'])
        ext = paired[(paired.split=='CIFAR-10.1') & (paired.paired_fits==15)]
        if len(ext):
            row = ext.iloc[0]
            lines.extend(['', f'CIFAR-10.1에서 학습 배정과 불확실도 배정의 정확도 차이는 {row.delta_pp:+.2f}%p였다. 감사 시드·최적화 시드·테스트 이미지를 모두 재표집한 95% 구간은 [{row.crossed_low:+.2f}, {row.crossed_high:+.2f}]%p였다.'])
    return '\n'.join(lines)

def timing_contrasts(timing):
    if timing.empty:
        return ''
    pairs=timing.pivot_table(index=['classes','rep'],columns='route',values='total_s')
    if not {'gain','uncertain'} <= set(pairs.columns):
        return ''
    lines=[]
    for n, part in pairs.dropna().groupby(level='classes'):
        diff=part.gain - part.uncertain
        lines.append(f'CIFAR-{n}N에서 두 정책을 모두 실행한 {len(part)}개 쌍의 중앙시간은 예상 이득 {part.gain.median():.1f}초, 불확실도 {part.uncertain.median():.1f}초였다. 쌍별 차이의 중앙값은 {diff.median():+.1f}초였다.')
    return ' '.join(lines)

def write_report(checkpoint_dir=None, batch_dir=None):
    OUTPUT.mkdir(exist_ok=True)
    now = datetime.now(ZoneInfo('America/New_York'))
    n_done, partial = training_status(checkpoint_dir)
    batches = {}
    batch_dir = BASE/'cache/batch_checkpoints' if batch_dir is None else batch_dir
    for path in sorted(batch_dir.glob('*.pt')):
        if (RESULTS/'training'/(path.stem+'.json')).exists():
            continue
        try:
            record = checkpoint_metadata(path)
        except FileNotFoundError:
            continue
        completed_epochs = len(record['loss'])
        progress = record['progress']
        if completed_epochs >= partial.get(path.stem, 0):
            assert 0 < progress['next_batch'] < progress['total_batches']
            batches[path.stem] = dict(completed_epochs=completed_epochs, saved_batches=progress['next_batch'],
                                      total_batches=progress['total_batches'])
    opts = pd.read_csv(RESULTS / 'routing_primary.csv')
    checks = json.loads((RESULTS / 'verification.json').read_text())
    timed = RESULTS / 'measured_timing.csv'
    timing = pd.read_csv(timed) if timed.exists() else pd.DataFrame()
    ix = BASE / 'cache' / 'cifar101_eligible.npy'
    eligible101 = len(np.load(ix)) if ix.exists() else None
    training_dir = RESULTS/'training'
    scored_path = RESULTS/'scored_models.json'
    scored_tags = json.loads(scored_path.read_text()) if scored_path.exists() else []
    independent_done = sum(tag.startswith('10_') and (training_dir/(tag+'.cifar101.npz')).is_file()
                           for tag in scored_tags)
    status = dict(as_of_et=now.isoformat(timespec='seconds'), training_planned=100,
                  training_complete=n_done, epoch_at_capture=partial, batch_at_capture=batches, live_timing_done=len(timing),
                  training_scored=len(scored_tags), cifar101_models_scored=independent_done,
                  cifar101_models_planned=50,
                  live_timing_planned=20, cifar101_input=len(np.load(BASE/'cache'/'cifar10.1_v6_labels.npy')) if (BASE/'cache'/'cifar10.1_v6_labels.npy').exists() else 2000,
                  cifar101_eligible=eligible101,
                  external_primary_evaluated=(RESULTS / 'external_primary_decision.json').exists())
    (RESULTS / 'execution_status.json').write_text(json.dumps(status, indent=2))
    name = {'random':'무작위', 'uncertain':'불확실도', 'gain':'예상 이득'}
    main = []
    for n in (10, 100):
        for m in ('random', 'uncertain', 'gain'):
            arm = opts[(opts.classes==n) & (opts.route==m) & (opts['head']=='joint')]
            assert len(arm)==3
            v=arm.mean(numeric_only=True)
            main.append(f'| CIFAR-{n}N | {name[m]} | {v.fixed:,.1f} | {v.harmed:,.1f} | {v.net:.2f} | {v.damage:.2f} |')
    rows=pd.read_csv(RESULTS/'paired_outcomes.csv')
    intervals=[]
    for _, row in rows.iterrows():
        a=name[row.left.split('_')[0]]; b=name[row.right.split('_')[0]]
        intervals.append(f'| CIFAR-{row.classes}N | {a} − {b} | {row.net:+.2f} | [{row.ci_low:+.2f}, {row.ci_high:+.2f}] |')
    trtext = f'30에포크 학습 {n_done}/100회 완료.'
    if partial:
        trtext += ' 저장한 체크포인트에서 확인한 진행 중 조건은 ' + ', '.join(f'{key} {ep}/30' for key,ep in sorted(partial.items())) + '이다.'
    if batches:
        trtext += ' 에포크 안에서 추가로 저장된 진행도는 ' + ', '.join(
            f"{tag}의 {v['completed_epochs']+1}번째 에포크 {v['saved_batches']}/{v['total_batches']}배치"
            for tag,v in sorted(batches.items())) + '다.'
    if n_done == 0:
        trtext += ' 이 시점에 v2의 분류 정확도와 음의 로그우도는 미산출이다.'
    else:
        trtext += ' 완료된 조건의 테스트 정확도·음의 로그우도·클래스별 재현율은 downstream_metrics.csv와 downstream_class_recalls.csv에 기록한다.'
    if eligible101 is not None:
        trtext += (f' CIFAR-10.1 v6의 이미지 {eligible101:,}/2,000장이 학습·기존 테스트와의 중복 검사 후 남았다. '
                   f'이 독립 분할을 채점한 CIFAR-10 모델은 {independent_done}/50개다.')
    if len(timing)==20:
        keys={(n,i,r) for n in (10,100) for i in range(5) for r in ('gain','uncertain')}
        assert set(zip(timing.classes,timing.rep,timing.route))==keys and (timing.total_s>0).all()
        ttext=f'캐시 없는 CPU 추론 20/20회를 완료했다. 데이터셋별로 같은 감사 시드 17에서 두 정책을 각각 5회 실행했다. 20회 중 캐시 재생 대비 최종 라벨 일치율의 최솟값은 {timing.cached_label_agreement.min():.2%}였다.'
    elif len(timing):
        v = timing.iloc[0]
        ttext = f'실제 추론 {len(timing)}/20회 완료. 첫 실행은 CIFAR-{int(v.classes)}N {name[v.route]} 배정, 감사 시드 17이었다. 전체 {int(v.N):,}장에 ResNet-18을 실행하고 선택된 {int(v.extra):,}장에만 Wide-ResNet을 실행했다. {v.total_s:.1f}초가 걸렸으며 기존 첫 후보와 최종 라벨이 캐시 재생과 각각 {v.original_candidate_agreement:.2%}, {v.cached_label_agreement:.2%} 일치했다. 이는 단일 실행값이다. 전체 쌍이 모이면 데이터셋·정책별 5회 중앙값과 짝 차이를 계산한다.'
    else:
        ttext='두 정책의 캐시 없는 추론 시간 측정은 진행 중이다.'
    txrows='\n'.join(main); dxrows='\n'.join(intervals)
    fx=pd.read_csv(RESULTS/'factorial_effects.csv').query('review_mode == "reranked"')
    ablabels={'score':'기존 후보에 점수 제공','proposal':'새 후보 제안','interaction':'상호작용'}
    fxrows='\n'.join(f'| CIFAR-{int(r.classes)}N | {ablabels[r.effect]} | {r.delta:+.2f} | [{r.lo:+.2f}, {r.hi:+.2f}] |' for n in (10,100) for key in ablabels for _,r in fx[(fx.classes==n)&(fx.effect==key)].iterrows())
    verified=sum(checks[k]['rows'] for k in ('ledger_10','ledger_100'))
    external_note = ('외부 주 판정 파일이 생성되었다. 판정값과 두 신뢰한계는 external_primary_decision.json을 따른다.'
                     if status['external_primary_evaluated'] else
                     'ImageNet ReaL 외부 주 평가는 원본 검증 이미지 접근 대기 상태다. 기존 로그인으로 확인한 공식 Hugging Face 데이터 파일 요청은 HTTP 403이었다. 현재 검증한 원본 이미지는 0/50,000장이다. 공개 ReaL 정답을 열기 전에 분석 설정을 고정했다.')
    transfer_file = RESULTS/'source_transfer_status.json'
    if transfer_file.exists() and not status['external_primary_evaluated']:
        transfer = json.loads(transfer_file.read_text())
        external_note += f" E: 드라이브의 BITS 전송 기록({transfer['checked_at']})은 {transfer['state']}, 수신 {transfer['bytes_transferred']:,}바이트였다."
    coverage = pd.read_csv(RESULTS/'tool_coverage.csv').set_index('source') if (RESULTS/'tool_coverage.csv').exists() else None
    coverage_text = ''
    if coverage is not None:
        x=coverage.loc['xLAM']; a=coverage.loc['APIGen-MT']
        coverage_text = f" 12개 도구 계열, 원문 대상 일치와 요청 중복 제거를 거쳐 재생 가능한 대표 요청을 제공한 원본 레코드는 xLAM {int(x.covered_source_records):,}/{int(x.source_records):,}개({x.covered_record_pct:.2f}%), APIGen-MT 대화 {int(a.covered_source_records):,}/{int(a.source_records):,}개({a.covered_record_pct:.2f}%)였다. 표집한 600건은 각각 서로 다른 xLAM {int(x.sampled_distinct_source_records)}행과 APIGen-MT {int(a.sampled_distinct_source_records)}개 대화에서 나왔다."
    if status['external_primary_evaluated']:
        gate=json.loads((RESULTS/'external_primary_decision.json').read_text())
        decision='충족했다' if gate['pass'] else '충족하지 못했다'
        extstats=pd.read_csv(RESULTS/'external_operating_point.csv')
        external_note = (f"ImageNet ReaL에서 {int(extstats.eligible.iloc[0]):,}/{int(extstats.N.iloc[0]):,}장이 평가 가능했다. "
                         f"주 비교의 순수정 차이 {gate['net']['point']:+.2f}건, 보수적 하한 {gate['net']['lower']:+.2f}건, "
                         f"원래 정답 1,000장당 추가 손상 차이 {gate['harm']['point']:+.2f}건, 상한 {gate['harm']['upper']:+.2f}건으로 사전 성공 기준을 {decision}.")
    primary_intro=(f'ImageNet ReaL의 사전 기준을 {decision}' if status['external_primary_evaluated'] else
                   'ImageNet ReaL에 대한 결론은 외부 주 평가 후에 내린다.')
    exchange_intro=''
    if (RESULTS/'structural_revision'/'verification.json').exists():
        exchange_intro=('\n\n후속 실험에서는 같은 예산의 기준선과 두 가지 일대일 호출 교환을 새 감사 시드 8개에서 비교했다. '
                        '검수 재배정까지 학습한 방식의 순수정 차이는 1,000장당 CIFAR-10N −0.043건, CIFAR-100N +0.020건이었다. '
                        '확률 보정, 희소 오류 표집과 새로운 도구 호출 180건의 결과는 9절에 있다.')
    md=f'''# Data Quality & Evaluation v2 실험 결과

집계 시점 {now.strftime('%Y-%m-%d %H:%M %Z')} · CIFAR 개발 평가, 도구 호출 의미 평가, 독립 평가 진행 현황

검수할 수 있는 라벨이 5%이고 두 번째 모델을 호출할 수 있는 이미지가 10%일 때, CIFAR 두 데이터셋 모두 기존 불확실도 순위가 가장 많은 오류를 고쳤다. 무작위 배정 대비 1,000장당 추가 순수정은 CIFAR-10N +3.82건, CIFAR-100N +1.03건이었다. 예상 이득을 학습한 배정은 같은 예산에서 각각 3.24건, 0.93건 뒤졌다. 다음 운영 실험의 기준 정책으로 불확실도 순위를 유지한다. {primary_intro}{exchange_intro}

## 1. 같은 예산에서 어느 정책이 더 유리한가

CIFAR-10N은 random 1 주석으로 시작한 고유 이미지 50,000장, CIFAR-100N은 fine 주석 49,986장이다. 최초에 맞은 라벨은 각각 41,383개와 29,894개였다. 시드 17·29·43마다 CIFAR-10N의 기준 라벨 조회와 추가 모델 호출은 2,500·5,000건, CIFAR-100N은 2,499·4,999건이었다. 최초 감사 250건은 두 예산에 각각 포함했다. 남은 추가 호출의 10%는 공통 무작위 탐색에 썼다.

| 데이터 | 추가 호출 배정 | 고친 오류 | 훼손한 정답 | 순수정 / 전체 1,000장 | 손상 / 원래 정답 1,000장 |
|---|---|---:|---:|---:|---:|
{txrows}

각 수치는 3개 감사 시드의 평균이다. 순수정은 고친 오류에서 훼손한 정답을 빼고 평가 가능한 이미지 수로 나눈 값이다. 손상률은 처음부터 라벨이 맞았던 이미지 수를 분모로 쓴다. 이미지를 여러 번 평가한 시드 수가 표본 수를 늘리지는 않는다.

| 데이터 | 비교 순서 | 1,000장당 순수정 차이 | 짝지은 95% 구간 |
|---|---|---:|---:|
{dxrows}

같은 이미지에서 두 정책이 낸 결과를 짝짓고 중복 그룹을 단위로 10,000회 재표집했다. 이 구간은 사용한 감사 표본·행동과 개발 데이터에서 고른 릿지 강도에 조건부다. 학습 배정이 불확실도보다 더 훼손한 라벨은 CIFAR-10N에서 원래 정답 1,000장당 +0.49건 [−0.06, +1.05], CIFAR-100N에서 +0.65건 [+0.02, +1.29]였다. 주 비교의 순수정 차이는 각 데이터셋에서 세 시드 모두 음수였다.

## 2. 예상 이득 배정은 어디에서 손해를 봤나

CIFAR-10N에서 예상 이득 배정은 불확실도 배정보다 평균 141.7건을 덜 고치고 정답을 20.3건 더 훼손했다. CIFAR-100N에서는 각각 27.0건, 19.3건이었다. 두 자료 모두 원래 주석에 대한 모델 확률이 가장 낮은 하위 20%에서 손실이 집중됐다. 이 구간의 순수정 차이는 1,000장당 −15.20건과 −5.80건이었고, 나머지 80%에서는 −0.25건과 +0.29건이었다.

250건의 감사 표본 중 추가 정보를 본 뒤 의사결정 효용이 상승한 학습 사례는 시드별 CIFAR-10N 2·9·7건, CIFAR-100N 5·5·10건이었다. 희소한 표적으로 적합한 릿지는 보지 않은 행에서 예상 이득 순위를 잘 가르지 못했다. CIFAR-100N에서 예측 이득 하위·상위 10%의 사후 실현 효용은 각각 0.00708·0.00287이었다. 감사 수가 유일한 원인인지는 이 실험으로 판별할 수 없다.

릿지 강도 1·10·100 중 두 개발 데이터셋의 불확실도 대비 최악 순수정 차이가 가장 큰 100을 선택했다. 각 후보의 최악 평균은 −3.75, −3.54, −3.24였다. 선택 후 외부 판정 기준을 유지했다.

## 3. 두 번째 모델의 점수와 새 라벨 후보의 효과

동일 이미지에 Wide-ResNet-50-2를 실행하고, 기존 두 후보에 대한 정량 점수와 새로운 최상위 후보의 공개 여부를 독립적으로 바꿨다. 검수 순위를 각 조건에서 다시 정했을 때의 효과는 다음과 같다. 주효과는 상대 요인의 두 수준에 걸친 평균이다.

| 데이터 | 바꾼 정보 | 1,000장당 순수정 차이 | 짝지은 95% 구간 |
|---|---|---:|---:|
{fxrows}

CIFAR-100N에서 새 후보를 허용하면 기존 두 후보에 없던 정답이 평균 249.3건 추가됐다. 추가 후보와 점수를 모두 공개한 조건에서 그 후보를 자동 채택해 고친 오류는 13.7건, 새로 훼손한 정답은 21.7건이었다. 추가 모델은 두 데이터셋 모두에서 기존 후보를 판별하는 데 도움을 주었다. 후보 확장을 운영에 채택하려면 새 후보 채택의 정밀도를 따로 개선해야 한다. 검수 행 고정 조건, 저비용 후보 대조군, 세 효과에 대한 Holm 보정값도 재현 자료에 수록했다.

## 4. 사람 주석, 비검수 행, 기존 기준선

| 평가 | CIFAR-10N | CIFAR-100N |
|---|---|---|
| 동일 호출·검수 예산, 2단계 결정기 | 불확실도 65.73, 학습 62.86 | 불확실도 66.19, 학습 65.41 |
| 검수 결과를 같은 그룹의 비검수 행에 전파한 추가 순수정 | 10-최근접 −33.14, 계층 갱신 −1.27 | 10-최근접 −14.78, 계층 갱신 +0.82 |
| v1 파일럿 재현, 10% 추가 호출 | 무작위 62.26, 불확실도 66.29 | 무작위 66.54, 불확실도 67.17 |
| v1 파일럿 재현, 추가 호출 0%·100% | 61.69·67.71 | 66.25·67.55 |

단위는 평가 대상 1,000장당 순수정이다. 전파 실험에서는 직접 검수하지 않은 행만 분모로 삼고 크기 구간 안에서 그룹 단위로 실험군을 무작위 배정했다. 계층 갱신의 효과는 시드마다 달랐다. v1 파일럿은 남은 호출을 모두 우선순위에 쓴 조건이고, v2는 공통 탐색 슬롯을 포함한다.

CIFAR-10N에서 저장된 두 번째 사람 응답을 조회해 채택했을 때, 불확실도 순위는 1,000장당 48.37건을 순수정했고 무작위 순위는 34.63건이었다. 같은 순서로 반응 수용을 학습하면 47.25·37.93건, 세 번째 응답까지 쓴 다수결은 42.80·37.82건이었다. 모든 조건에서 총 조회 수는 2,500회였다. 초기 250행에 대한 기준과 두 번째 응답을 각각 차감했고, 세 번째 응답도 별도로 차감했다. 실제 과거 응답을 이용한 오프라인 배정 평가다.

높은 합의도의 CIFAR-10N aggregate에서는 AUM 검수가 33.54건으로 불확실도 배정 30.69건과 학습 배정 29.49건을 앞섰다. 같은 비교에서 random 1은 46.90·66.02·62.78, worst 주석은 49.64·152.01·148.77이었다. AUM, 고손실, Confident Learning 비교에는 기록된 v1 순위를 사용했다. CIFAR-100N에서는 근접 중복으로 3행 폴드가 달라져 기존 비교법의 특징 생성 폴드에 이 차이가 남는다. 예산·오수정 가중치·결정기 조합 318개 행은 budget_risk_grid.csv에 담았다.

## 5. 함수 호출의 의미 오류 600건

xLAM에서 450건, APIGen-MT에서 150건을 가져와 원 요청에 실제로 등장하는 대상과 도구 인수를 연결했다. 계열당 50건으로 대상 혼동, 수량 오류, 조회·변경 혼동, 동등한 호출, 정상 호출을 각각 10건씩 구성했다. 12개 계열을 하나씩 통째로 제외하고 같은 요청 템플릿의 학습 사례를 제거했다. 공개된 요청·스키마·로컬 실행 결과만으로 수정한 뒤 별도 평가기가 허용 결과와 상태를 채점했다.{coverage_text}

| 수정 방법 | 최종 정답 / 600 | 고친 오류 | 훼손한 정답 | 기대와 다른 최종 상태 | 순수정 / 1,000건 |
|---|---:|---:|---:|---:|---:|
| 스키마·편집거리 | 240 | 0 | 0 | 141 | 0.00 |
| 스키마·실행 가능성 | 240 | 0 | 0 | 141 | 0.00 |
| 요청 문맥과 실행을 사용하는 규칙 | 513 | 301 | 28 | 87 | 455.00 |
| 동일 신호를 쓰는 로지스틱 회귀 | 535 | 315 | 20 | 65 | 491.67 |

학습 정책 정확도 89.17%와 문맥 규칙 85.50%의 차이는 +3.67%p였다. 도구 계열을 단위로 한 짝지은 95% 구간은 [−17.34, +21.67]%p였다. 학습 모델은 6개 계열에서 앞섰고 5개는 동률, 장보기 결제에서는 0/50 대 43/50이었다. 반대로 소매 주문 서비스에서는 40/50 대 4/50이었다. 조회·변경 혼동만 보면 학습은 96/120, 규칙은 105/120이었다. 이 결과는 공통 스키마와 통제된 로컬 상태에서 주입한 오류의 복구를 측정한다. 자연 발생 오류율과 실서비스 성공률은 이번 수치로 추정할 수 없다. 독립적인 사람 평가자 두 명의 신규 판정은 수행하지 않았다.

## 6. 독립 평가, 실행 비용, 재현성

{external_note} 사전 성공 기준은 불확실도 대비 순수정 점추정 +2.0건/1,000장 이상, 단측 97.5% 하한 0 초과, 원래 정답 1,000장당 추가 손상의 단측 97.5% 상한 +1.0 이하를 모두 만족하는 것이다. CIFAR 개발 결과와 통제된 도구 호출 결과는 이 주 판정에 포함하지 않는다.

{trtext} 최적화 시드는 11·23·37·53·71이다. 두 데이터셋 각각 원래 라벨 5회와 v1·불확실도·예상 이득 정제 라벨 각 15회를 학습한다. 원래 라벨 대비 2에포크 v1 수치는 새로운 30에포크 결과와 구분한다.
{finished_test_summary(n_done)}

{ttext} Intel Xeon Platinum 8573C에서 Python 3.12.14, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu로 측정했다. 추론은 FP32, CPU 두 스레드, 최대 배치 128을 사용했다. 동일 호스트에서 학습도 진행된 동안의 경과시간이다. 이미 계산해 둔 CIFAR 특징은 두 데이터셋 학습·테스트를 합쳐 모델당 120,000장 분량이다. 오프라인 특징 생성과 3폴드 헤드 적합 비용은 위 추론 시간에 들어가지 않는다. 원래 특징 생성 로그의 57,344번째 인덱스까지 누적 시간은 CIFAR-10에서 두 모델 각각 433.2·428.5초, CIFAR-100에서 107.1·695.2초였다. 이들은 해당 실행의 전체 시간에 대한 하한이다. {timing_contrasts(timing)}

기존 ZIP의 SHA-256과 내부 파일 111개의 해시가 모두 일치했다. v1 후보를 전체 행에서 대조했고, 기존 정책 최종 라벨이 시드별 보관본과 일치했다. 근접 중복은 해밍 거리 2 이하, 임베딩 코사인 유사도 0.995 이상으로 정의해 폴드를 묶었다. DuckDB로 주 비교 행동 {verified:,}행을 다시 집계해 고침·손상·조회량을 대조했다. 이 행 수에는 같은 이미지의 여러 시드와 정책이 포함된다. 미구매 점수 무작위 치환과 미검수 참조 순열에 대해 여섯 데이터셋·시드 조합에서 배정이 보존됐다.

## 근거 자료

기본 표는 routing_primary.csv, paired_outcomes.csv, paired_cifar.csv, paired_slices.csv에서 재집계할 수 있다. 요인 효과와 후보 채택 수는 factorial_effects.csv와 factorial_10.csv·factorial_100.csv, 그룹 결과는 group_randomization.csv, 도구별 성능은 tool_family_accuracy.csv에 있다. external_lock.json에는 외부 개봉 전 방법·시드·코드 해시가, execution_status.json에는 이 보고서 시점의 실행 수가 기록돼 있다.

원천 데이터와 평가 정의. [CIFAR-N](https://github.com/UCSC-REAL/cifar-10-100n) · [ImageNet ReaL](https://github.com/google-research/reassessed-imagenet) · [ImageNet ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/) · [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1) · [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) · [APIGen-MT](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k)
'''
    for filename in ('supplement_ko.md', 'openimages_test_ko.md'):
        supplement = RESULTS / 'alternative_datasets' / filename
        if supplement.exists():
            md = md.rstrip() + '\n\n' + supplement.read_text(encoding='utf-8')
    diagnosis = RESULTS / 'failure_analysis' / 'analysis_ko.md'
    if diagnosis.exists():
        md = md.rstrip() + '\n\n' + diagnosis.read_text(encoding='utf-8')
    if (RESULTS/'structural_revision'/'verification.json').exists():
        from exchange_report import render
        md = md.rstrip() + '\n\n' + render()
    partial_label_review = RESULTS / 'structural_revision' / 'Partial_Label_Review_KO.md'
    if partial_label_review.exists():
        md = md.rstrip() + '\n\n' + partial_label_review.read_text(encoding='utf-8')
    learned_targets = RESULTS/'partial_training'/'Results_KO.md'
    if learned_targets.exists():
        md = md.rstrip() + '\n\n' + learned_targets.read_text(encoding='utf-8')
    history_path = RESULTS/'partial_training'/'resume_history.json'
    if history_path.exists():
        history = json.loads(history_path.read_text())
        spans = ' · '.join(f"{row['last_saved']}~{row['recovery_observed_approx']}경" for row in history['observations'])
        md += (f"\n\n후속 CIFAR-100 손실 제외 대조군의 복구 기록({history['date']}, 미국 동부시간). "
               f"마지막 저장부터 재개를 확인한 시각까지의 구간은 {spans}이었다. "
               "재개 후 각각 8·11·14·15번째 에포크 저장을 확인했다. 정확한 종료 시각과 원인은 확인되지 않았다. "
               "학습시간에는 체크포인트에 기록된 누적 실행시간을 사용했다.\n")
    resume_file = RESULTS/'cpu_resume_20261122.json'
    if resume_file.exists() and json.loads(resume_file.read_text()).get('original_raw_recovery'):
        md += ('\n원래 CIFAR-100 원본 라벨 모델은 11월 22일 06:27경(미국 동부시간)에 세 번째 에포크와 다음 에포크 일부를 저장했다. '
               '08:53경 실행 잠금이 풀려 있어 저장된 배치에서 재개했다. 두 관측 사이 약 146분의 정확한 중단 시각과 원인은 알 수 없다. '
               '세 번째 에포크까지 저장된 학습시간은 368.4초이고, 관측 간격은 여기에 더하지 않았다.\n')
    if (RESULTS/'original_raw_resume_history.json').exists():
        md += '\n11월 22일 원본 라벨 모델에서 마지막 배치 저장과 다음 잠금 점검 사이에 두 차례 더 공백을 관측했다. 미국 동부시간 09:01~10:32(약 91분), 10:39~11:52(약 73분)였다. 각 점검에서 학습 잠금이 풀려 있었고 저장된 배치부터 재개했다. 정확한 종료 시각과 원인은 확인되지 않았으며 이 구간을 학습시간으로 산입하지 않았다.\n'
    adaptive_history = RESULTS / 'adaptive_recovery_20261122.json'
    if adaptive_history.exists():
        recovery = json.loads(adaptive_history.read_text())
        md += ('\n후속 CIFAR-100 적응형 모델(감사 시드 101, 최적화 시드 11)은 미국 동부시간 '
               f"{recovery['last_checkpoint_approx']}경 배치를 저장했다. "
               f"{recovery['resume_observed_approx']}경 학습 잠금이 풀린 것을 확인해 해당 배치에서 재개했다. "
               f"30에포크 누적 학습시간은 {recovery['committed_training_seconds']:.1f}초다. "
               '저장과 재개 사이의 관측 공백은 이 시간에서 제외했다. 정확한 중단 시각과 원인은 확인되지 않았다.\n')
    if (RESULTS / 'recovery_20261122_2137.json').exists():
        md += ('\n11월 22일 21:37경 미국 동부시간에 원래 작업 폴더가 비어 있어 22판에서 복원했다. '
               'CIFAR-10 불확실도 배정(감사 29, 최적화 11)은 앞서 9에포크까지 관측됐지만 '
               '복원본은 6에포크와 다음 192/391배치를 보존했다. 다른 CPU에서 재계산한 7에포크 '
               '손실은 0.4249였고 이전 로그는 0.4262였다. 21:50경의 10에포크와 160배치를 '
               '22:22경부터 이어갔다. 중단 시각은 알 수 없으며 관측 사이 공백은 학습시간에서 제외했다.\n')
    REPORT.write_text(md,encoding='utf-8')
    return status
if __name__ == '__main__':
    print(json.dumps(write_report(), ensure_ascii=False))
