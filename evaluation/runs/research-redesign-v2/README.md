# 후속 연구 재설계 평가

64문항을 `benchmark.json`에 고정한 뒤 실행했다. 단일 사실, 복수 사실, 조건 목록, 비교의 네 유형마다 새 의도 8개와 두 표현이 있다. 설명형 32문항에는 정답 강의명이 나타나지 않는다. 정답 근거와 조건 목록의 답은 CSV에서 검증했다.

- **Dense**는 Snowflake 원문 질문 검색과 기존 질의 분석기의 필드 필터를 사용한다.
- **정답 라벨 대조 학습**은 질문 원문과 기존 훈련 구간을 사용해 동결 임베딩 위에 어댑터를 학습한다. Dense와 같은 필터를 사용한다.
- **새 근거 검색**은 같은 학습 검색기 위에서 질의 분석, 강의·교수별 근거 묶기, 필드별 근거 확보, 비교 대상별 검색을 적용한다. 점수와 카탈로그 범위로 검증할 수 있는 전체 목록에는 전체 후보를 검사한다.
- **정답 라벨 RGL**은 대조 학습과 같은 라벨과 입력으로 검색 성능을 비교한다.

계획 분석 및 자유 답변 생성에는 기존 로컬 Qwen3-4B 4비트 스냅샷을 사용한다. 답변 비교는 규칙으로 채점한다. 조건 목록에서는 목록에 없는 강의가 끼어들거나 정답이 누락되면 오답이다. 부트스트랩은 표현이 같은 의도에 속하도록 함께 추출했다.

## 재현

저장소 루트의 PowerShell에서 기존 `models/followup-runtime`과 로컬 모델 파일을 사용한다. 아래의 `--prior` 및 `--history` 기본값은 앞선 ESPRESSO 재측정 실행의 평가셋, 라벨 로그, 동결 임베딩이다. 결과가 있으면 해당 파일을 보존할 수 있도록 새 폴더를 사용한다.

```powershell
$python = '.\models\followup-runtime\Scripts\python.exe'
$run = '.\evaluation\runs\research-redesign-repeat'
$cache = '.\models\research-redesign-repeat'
$model = '.\models\lecture-evidence-repeat.npz'
New-Item -ItemType Directory -Path $run
Copy-Item -LiteralPath '.\evaluation\runs\research-redesign-v2\benchmark.json' -Destination (Join-Path $run 'benchmark.json')
foreach ($stage in @('train', 'plan', 'encode', 'answer')) {
    & $python -B -u -X utf8 -m evaluation.espresso_study.redesign $stage --run $run --cache $cache --model $model --batch-size 8
    if ($LASTEXITCODE -ne 0) { break }
}
& $python -B -X utf8 -m evaluation.espresso_study.redesign_report --run $run
```

## 챗봇에서 실행

```powershell
$env:HF_HUB_CACHE = (Resolve-Path .\models).Path
$env:HF_HUB_OFFLINE = '1'
$env:LECTURE_RAG_MODE = 'research'
$env:LECTURE_RESEARCH_MODEL = (Resolve-Path .\models\lecture-evidence-v1.npz).Path
& .\models\followup-runtime\Scripts\python.exe -B -u -X utf8 -m uvicorn api_server:app --host 127.0.0.1 --port 8000
```

`research` 모드는 이 실행에서 만든 CSV 해시와 일치하는 모델을 읽는다. 기존 `followup`과 `baseline`도 선택할 수 있다. CPU에서 질문을 임베딩하고 GPU에서 텍스트를 생성한다.

저장소에는 검색기에 쓰는 [CL 어댑터](../../../models/lecture-evidence-v1.npz), 비교한 [RGL 어댑터](../../../models/lecture-evidence-v1-rgl.npz), [동결 훈련 벡터](../../../models/espresso-remeasurement-v1/embeddings.npz)와 [평가 질의 벡터](../../../models/research-redesign-v1/new-queries.npz)가 있다. [가중치 검증 방법](fine-tuning.html#replay)으로 같은 입력에서 어댑터 재학습을 확인할 수 있다.

같은 64문항으로 범위 검증 수정 후 결과를 다시 측정했다. 초기 결과는 [별도 기록](../research-redesign-v1/metrics.json)에 남겼다. 수정 전에 고정한 [별도 평점 조건 12문항](../research-redesign-scope-check/benchmark.json)은 같은 단계로 실행했다.
