# Data Quality & Evaluation v2 실험 재현

결과 보고서는 deliverables/Data_Quality_Evaluation_v2_Results_KO.md에 있다. 표, 이미지별 행동, 설정 해시와 진행 기록은 dqv2/results에 있다. 체크포인트 캡처 시점의 완료 조건과 에포크는 execution_status.json에 기록한다. 파일 경로는 ZIP을 해제한 최상위 디렉터리를 기준으로 한다.

## 환경과 원본

이 실행은 Linux x86-64, Python 3.12.14, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu에서 수행했다. dqv2/requirements.txt에 분석 환경 버전이 들어 있다. CLI 예시의 python은 이 환경의 파이썬을 가리킨다. 기존 v1 패키지도 동일 경로에 수록했다. bootstrap_assets.py는 그 ZIP에 있는 원래 진단 NPZ 6개를 네트워크 호출 전에 audit/cache에 바이트 그대로 복원하고 SHA-256을 대조한다. audit/cache에 원래 CIFAR 주석과 정제 라벨의 인덱스를 보존했고 dqv2/cache에는 3개 시드별 학습 표적, 실제 측정용 폴드 헤드와 합쳐진 중복 그룹이 있다.

```sh
python -m pip install -r dqv2/requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python dqv2/bootstrap_assets.py ledgers
python dqv2/external.py lock
python dqv2/development.py
python dqv2/inference.py
python dqv2/tool_summary.py
python dqv2/paired_outcomes.py
python dqv2/validation.py
```

위 경로는 보관된 모델 출력을 이용한다. inference.py는 보관된 요인 실험과 그룹 실험 행별 결과도 읽는다. 원본 모델 특징에서 모두 다시 계산하는 순서는 아래와 같다. public CIFAR 아카이브, CIFAR-N 사람 응답, 공개 가중치와 CIFAR-10.1 v6 해시를 확인한다. 실제 함수 호출 사례를 재생성할 때는 사용자 소유 xLAM 원본을 upload/xlam_function_calling_60k.json에, 공개 APIGen 파일을 audit/data/apigen-mt_5k.json에 둔다. function_semantics.py에 두 입력의 SHA-256이 고정돼 있다. 공개 CIFAR-N 원천 파일이 네트워크상에서 바뀌면 해시 검증이 실행을 중단한다.

```sh
python dqv2/bootstrap_assets.py full
python dqv2/features.py
python dqv2/export_heads.py
python dqv2/development.py
python dqv2/extensions.py
python dqv2/sensitivity.py
python dqv2/function_semantics.py
python dqv2/tool_summary.py
python dqv2/inference.py
python dqv2/paired_outcomes.py
python dqv2/validation.py
```

## 학습, 독립 채점, 추론 시간

중간 모델에는 파라미터, SGD 모멘텀, 난수 상태, 에포크별 손실이 들어 있다. 작업 단위는 데이터셋, 라벨 정책, 감사 시드, 최적화 시드의 조합이다. 각 조합은 마지막 에포크에서 이어진다. 중복 제거된 30에포크 완료 기록은 results/training에, 진행 중인 가중치는 cache/checkpoints에 있다. 같은 작업 디렉터리에서 기존 실행이 진행 중이라면 해당 큐가 계속 소유한다. 아래 명령은 복원한 새 작업 공간이나 기존 작업이 종료된 공간에서 사용한다.

```sh
python dqv2/bootstrap_assets.py training
python dqv2/training_queue.py --jobs 2 --threads 2 --device cpu
python dqv2/score_completed.py
python dqv2/timing.py
python dqv2/report_status.py
```

학습과 병행해 완료 조건을 채점하려면 별도 프로세스에서 python dqv2/score_completed.py --watch를 실행한다. 정제 정책은 독립 점수로 선택하지 않는다. CIFAR-10.1의 2,000장 모두 원래 학습 및 테스트 이미지와의 중복 검사 후 남았다. 원본 테스트의 고유 평가 행은 CIFAR-10 10,000장과 CIFAR-100 9,988장이다. 측정 비용은 CPU 스레드와 다른 프로세스의 실행 유무에 따라 달라진다.

11월 21일에 다음 조건을 시작할 때 강제 종료가 반복돼 동시 모델 수를 1로 줄였다. 큐는 SIGKILL로 끝난 조건의 잠금을 유지하고 30초부터 최대 5분까지 간격을 늘려 재시도한다. 공용 임시 공간이 가득 찼던 시점에 사용한 복원 명령은 아래와 같다. 실제 실행 중인 큐가 있으면 flock이 새 실행을 막는다. 원래 별도 조건인 10_raw_0_11이 이미 끝났거나 그 조건의 잠금을 보유한 학습이 진행 중일 때 이 명령을 사용한다.

```sh
mkdir -p dqv2/cache/runtime-tmp
export TMPDIR="$PWD/dqv2/cache/runtime-tmp"
export MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536 MALLOC_MMAP_THRESHOLD_=131072
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=4 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
flock -n dqv2/logs/queue.process.lock python -u dqv2/training_queue.py --initial-raw-active --batch-checkpoints --jobs 1 --threads 2 --device cpu
```

보고서의 전체 에포크는 저장한 체크포인트의 손실 이력에서 읽는다. 중간 저장 모드에서는 첫 8개 배치와 이후 32배치마다 같은 모델·SGD 모멘텀, 이번 에포크의 샘플 순열·다음 배치 번호, 누적 손실, 증강 난수 상태를 cache/batch_checkpoints에 보존한다. 복구 시 같은 배치에서 이어지고 ZIP에는 해당 시점의 파일이 함께 들어간다. 경과시간에는 저장된 구간의 학습만 더한다. 첫 에포크가 완료되기 전에는 저장된 배치 수만 표시한다.

동결한 원 코드와 중단 복구의 수치 일치 여부는 `python dqv2/verify_batch_recovery.py`로 검산한다. CIFAR-100 원본 512장에서 128장씩 네 번 업데이트하고, 두 번째 배치에서 중단해 재개한 경로의 완성된 에포크 손실, 모델 텐서 122개, SGD 모멘텀 텐서 62개, 다음 난수 상태가 원 코드와 비트 단위로 일치했다. 이 검산은 100회 학습에 합산하지 않는다. 양쪽 경로 모두 마지막 채점과 완료 마커 기록에는 동결한 downstream.py를 사용한다.

## ImageNet ReaL

공식 검증 이미지 파일 ILSVRC2012_img_val.tar의 MD5는 29b22e2961454d5413ddabcf34fc5622다. 앱에서 내려받은 분할 파일의 경우 원본 TAR와 동일한 체크섬을 보장할 수 있는 정식 형식 또는 이미지 단위 동일성을 입증하는 별도 변환 검증이 필요하다. 검증된 원본으로 아래 명령을 순서대로 실행한다. extract는 이미지만 열고 score가 공개 ReaL 정답을 사용한다.

```sh
python dqv2/external.py lock
python dqv2/external.py extract --tar /path/to/ILSVRC2012_img_val.tar --threads 4
python dqv2/external.py score
```

## 결과표와 독립 검사

| 파일 | 내용 |
|---|---|
| routing_primary.csv, ledger_10.parquet, ledger_100.parquet | 같은 행에서 고친 오류, 훼손한 정답, 기준·모델 조회와 최종 행동 |
| paired_outcomes.csv, paired_cifar.csv, paired_slices.csv | 동일 이미지의 정책 차이, 조건부 95% 구간, 기준 라벨 확률·빈도별 결과 |
| factorial_effects.csv, factorial_10.csv, factorial_100.csv | 후보와 점수 효과, 다중 검정, 후보 발견 및 채택 수 |
| human_repeat.csv, group_randomization.csv, annotation_quality.csv | 사람 응답 배정, 비검수 그룹 전파, 원래 주석 품질별 비교 |
| tool_methods.csv, tool_family_accuracy.csv, tool_paired_family.csv | 통제된 함수 호출 결과, 계열별 평가와 불확실성 |
| measured_timing.csv, execution_status.json | 실제 모델 호출 시간, 완료 수, 모델 진행 상태 |
| downstream_score_checks.csv | 완료 모델의 원본 예측으로 다시 센 정답 수, 정확도의 이미지 단위 Wilson 95% 구간, 음의 로그우도와 매크로 재현율 |
| external_lock.json, verification.json, SHA256SUMS.json | 분석 설정, 독립 집계·누출 검사, 파일별 무결성 |
| failure_analysis/recounts.json, failure_analysis/analysis_ko.md | 추가 모델 배정의 시드별 겹침, 사람·자동 수정과 손상, 예산별 비교, 첫 세 학습 조건의 확률 보정, 희소 오류, 도구 계열별 손상과 독립 검산 |
| alternative_datasets/ | CIFAR-10H 정책별 집계·행별 결정, Open Images V7 검증 분할의 기계 태그·사람 판정 연결, 이미지 접근 표본, 독립 검산 |

### 고정 정책의 실패 사례 검산

위의 `bootstrap_assets.py training`으로 테스트 라벨을 복원한 후 `python dqv2/policy_diagnostics.py`를 실행하면 `dqv2/results/failure_analysis/recounts.json`을 다시 만든다. 실행에는 행별 결정과 감사 시드 17·최적화 시드 11의 두 정제 모델 및 같은 최적화 시드로 원래 라벨에서 학습한 모델의 30에포크 예측이 필요하다.

### 예산을 유지한 호출 교환과 보호 규칙

공개 CIFAR 원본·가중치·특징까지 재생성할 때는 위의 `bootstrap_assets.py full`과 특징 생성 절차를 사용한다. Open Images의 실측 입력 픽셀은 `openimages_policy_data.py`가 복원한다. ZIP의 `rare_features_*.npz`, `probe_cifar101_features.npz`, `calibration_split_*.npz`에는 이미 계산한 보조 평가용 특징과 분할이 있다. 도구의 원문 재생성에는 위에서 명시한 원본 xLAM 및 APIGen-MT 파일이 필요하다. 공개된 결과는 원본 요청을 재수집하지 않고도 행별 기록에서 검산할 수 있다.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python dqv2/exchange_policy.py
python dqv2/exchange_rare.py
python dqv2/exchange_tools.py
python dqv2/exchange_calibration.py
python dqv2/exchange_probe.py
python dqv2/exchange_verify.py
python dqv2/exchange_check_scores.py
python dqv2/exchange_replay_controls.py
python dqv2/posthoc_comparisons.py
python dqv2/package_results.py
```

`dqv2/results/structural_revision`에 시간과 SHA-256을 기록한 본 설계·보조 분류 설계, 모든 비교의 시드별 결과, 이미지별 행동과 검산 결과가 있다. 온도 보정은 새 30에포크 예측이 준비된 모델만 추가한다. `report_status.py`와 `package_results.py`는 갱신된 보정 수와 보고서 9절을 함께 작성한다.

9.7절의 부분 라벨 분석은 기존 자동 교체와 기초 후보 점수 순서를 고정하고 CIFAR-N의 원래 기준 라벨로 채점한다. `python dqv2/bootstrap_assets.py ledgers`로 공개 주석을 복원한 뒤 `OPENBLAS_NUM_THREADS=1 python dqv2/partial_label_review.py`를 실행한다. 결과는 `dqv2/results/structural_revision/partial_label_review.json`에 기록된다. `Partial_Label_Review_KO.md`에는 이 진단과 아직 재학습하지 않은 후속 제안이 있다.

복구 ZIP에는 모든 실제 30에포크 완료 기록과 예측, 진행 중인 전체 체크포인트, 데이터셋별 최근 완료 가중치, CIFAR-10.1 채점 대기 가중치가 들어간다. 이전 ZIP의 진행 중 모델이 이미 완료됐으면 학습 손실 이력의 접두부를 완료 JSON과 비교할 수 있다.

### 대체 데이터셋 보조 평가 재현

프로젝트 루트에서 실행한다. CIFAR-10H 재생에는 위의 `python dqv2/bootstrap_assets.py full`로 복원한 ResNet-18 및 Wide-ResNet 특징과 ZIP에 있는 세 개의 개발용 출력층이 필요하다. Open Images의 검증 CSV와 CIFAR-10H 응답 행렬은 공개 배포처에서 해시를 검사해 내려받는다. Open Images 독립 테스트 분할과 ImageNet 원본은 이 절차에 사용하지 않는다.

```sh
python dqv2/results/alternative_datasets/fetch_sources.py
python dqv2/results/alternative_datasets/openimages.py
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python dqv2/results/alternative_datasets/cifar10h.py
python dqv2/results/alternative_datasets/verify.py
```

### Open Images V7 테스트 이미지의 두 검수 정책 비교

공식 테스트 분할에서 이미지당 기계 태그 하나의 유지·삭제를 평가한다. 대상 태그 47개, 두 모델의 클래스 대응표, 표집 순서, 특징, 예산, 감사 시드와 신뢰구간은 `dqv2/results/openimages_policy/protocol.json`에 있다. 공개 테스트 CSV 두 개와 평가할 이미지를 내려받아 CPU에서 실행한다. 사람 판정의 존재 여부만으로 대상 후보를 구성하고, 선택한 이미지의 과거 사람 판정은 예산에 포함된 감사·검수와 마지막 채점에서만 사용한다. 공개 모델 가중치는 프로젝트의 `bootstrap_assets.py full` 또는 기존 `audit/images.py`의 `encoder`가 복원한다.

```sh
OPENBLAS_NUM_THREADS=1 python dqv2/openimages_policy_data.py
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 python dqv2/openimages_policy.py
OPENBLAS_NUM_THREADS=1 python dqv2/verify_openimages_policy.py
```

`cohort.csv`에는 고정된 이미지 ID, 태그, 원 점수와 평가 입력 픽셀의 SHA-256이 있다. `decisions.npz`에는 실제로 구입한 추가 점수, 정책별 사람 조회와 최종 판정이 있다. `policy_counts.csv`, `test_results.json`, `verification.json`에서 각각 시드별 건수, 정책 차이와 조건부 95% 구간, 별도 검산 결과를 확인할 수 있다. 두 정책 간 중복된 모델 계산은 재사용하며 예산은 정책·시드별로 센다. 이 파일럿은 캐시 없는 시간 측정이나 ImageNet ReaL의 외부 주 판정에 합산하지 않는다. [공식 Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html)

[공개 CIFAR 원본](https://www.cs.toronto.edu/~kriz/cifar.html) · [CIFAR-N](https://github.com/UCSC-REAL/cifar-10-100n) · [ReaL 공식 평가](https://github.com/google-research/reassessed-imagenet) · [CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) · [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) · [APIGen-MT](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k)

## 9.8절 후보 집합 학습과 추가 호출 실험

2026년 11월 22일 02:20 EST에 고정한 실험 조건은 `results/partial_training/protocol.json`과 그 SHA-256에 있다. 감사 8개를 사용한 동결 특징 조건 144개와 별도 전체 ResNet-18 30에포크 조건 42개를 원래 100개 모델과 따로 센다. 추정한 포함 확률의 주 비교는 CIFAR-100에서 감사 101, 113, 127과 최적화 시드 11, 23을 짝지은 가변 후보 집합 대 동일 이미지 손실 제외이다.

프로젝트 루트에서 이전 ZIP의 완료 기록, 예측, `cache/checkpoints`, `cache/batch_checkpoints`, `cache/partial_full`을 먼저 복구한다. ZIP에 포함된 64차원 특징, OOF 교사 확률, 48개 표적은 해시를 검증한 원본이다. 원본 CIFAR 이미지와 사전학습 가중치는 `bootstrap_assets.py training`으로 복원한다. 이 복원에 사용하는 Python 환경은 `torch==2.7.1+cpu`, `torchvision==0.22.1+cpu`, `numpy==1.26.4`, `scikit-learn==1.8.0`, SciPy, pandas와 requests를 갖춰야 한다. 512차원 특징까지 필요한 최초 재생성이나 구 원본 모델 독립 검산은 다음 순서로 실행한다. `images.features`는 완성된 캐시를 다시 계산하지 않는다.

```sh
export PYTHONPATH="$PWD/dqv2:$PWD/audit"
export OPENBLAS_NUM_THREADS=1
python dqv2/bootstrap_assets.py training
python -c 'from images import prep,features; from pathlib import Path; [prep(n) for n in (100,10) if not Path(f"audit/cache/images{n}.npy").is_file()]; [features(n,"r18",threads=1) for n in (100,10)]'
python dqv2/partial_targets.py
python dqv2/partial_targets.py --purchased-diagnostics
python dqv2/partial_slices.py
python dqv2/partial_models.py
python dqv2/partial_fit.py --frozen
```

동결 모델은 학습에만 맞춘 64개 주성분에 동일 순열·SGD 8에포크를 적용한다. 학습률은 0.10에서 0.02로 cosine 감소, 모멘텀 0.9, 감쇠 0.0002, 배치 512다. 원래 정제 알고리즘의 명시적 단일 라벨을 .npz의 out에 보존했다. 후보 크기 2, 3, 3, K−1의 순서와 선택 조건은 protocol.json에 있다. 분포 교사, 가변 집합, 평균 MAE는 같은 대상 행을 사용한다. computed loss는 보류를 포함한 실제 전체 미니배치 수로 나눈다.

장시간 큐와 독립 채점기는 각각 별도 프로세스에서 다음 명령으로 실행한다. 위의 단일 모델 및 두 스레드 설정을 상속한다. 원래 큐는 반드시 앞 절에 있는 `--jobs 1 --batch-checkpoints --initial-raw-active` 복구 명령으로 실행한다. `resnet_cpu.lock`은 원래 및 후속 전체 모델에 공통이며, 현재 모델이 끝난 뒤 다음 프로세스가 새 모델을 시작한다. 각 후속 큐와 채점기에도 실제 flock 잠금이 있다. 운영자가 원래 큐나 추가 큐의 프로세스 잠금을 중복으로 감싸면 안 된다. 원래 큐만 앞 절처럼 외부 queue.process.lock이 필요하다. 이미 완료한 원래 raw와 20회 타이밍은 다시 실행할 필요가 없다.

```sh
python -u dqv2/partial_fit.py --deep-queue
python -u dqv2/partial_score.py --watch
```

후속 full 상태는 `cache/partial_full/<classes>_<audit>_<arm>_<opt>.epoch.pt` 및 같은 이름의 `.batch.pt`에 저장한다. 상태에는 SGD 모멘텀, 학습·증강 순열 상태, 다음 배치 위치, 확정 에포크, 프로토콜·표적 서명이 들어 있다. 출력 파일은 `results/partial_training/frozen` 또는 `resnet30`에 있다. 완료 JSON이 가리키는 예측 SHA-256, 데이터 ID, 실측 에포크, 중복 조건의 원본 참조를 확인한다. 같은 표적 내용과 학습 초기 조건에만 적합을 공유한다. CIFAR-10 모델은 같은 원시 예측 파일 안에 CIFAR-10.1의 ext 및 extidx를 함께 저장한다. 공개 주석 및 별도 분류 정답은 결정 파일과 예측 파일이 각각 고정된 뒤 채점에 쓴다.

```sh
python dqv2/partial_score.py --refresh
python dqv2/exchange_calibration.py
python dqv2/exchange_check_scores.py
python dqv2/package_results.py --previous /absolute/path/to/latest_verified_archive.zip
```

동결 분류기의 141개 고유 예측 파일은 부동소수점 예측의 비트를 무손실 압축해 ZIP에 넣는다. 새로 적합된 조건이 있으면 이 수는 frozen_archive_index.json의 실제 원본 수를 따른다. `OPENBLAS_NUM_THREADS=1 python dqv2/frozen_archive.py restore`가 원래 경로와 NPZ 바이트 전체 SHA-256을 복구하며 bootstrap의 training 모드에서도 자동 실행된다. 보관 부호화는 이미 고정한 예측과 공통 특징만 사용하고 정답을 읽지 않는다.

출판 전 `capture_continuity.json`에서 이전 보관본의 완료 마커·예측, 부분 에포크별 손실 이력 접두부, 이어진 배치와 에포크 내 순열의 길이·해시를 확인한다. 같은 에포크를 잇는 경우 이전 보관본과 순열이 동일해야 한다. 최근 보관본의 조건 합집합이나 가중치 진행을 포함하지 못하면 패키징이 중단된다. 정식 ImageNet ReaL의 승인 조건과 CIFAR 외부 판정의 용도는 원 설계대로 적용한다.
