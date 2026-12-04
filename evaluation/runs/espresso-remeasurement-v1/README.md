# 후속 연구 재측정

원문은 저장소의 `후속 연구` 폴더와 `docs/research-notes/후속 연구.md`에서 확인할 수 있다. 원문의 수치는 실험 설계 예시다. 이 디렉터리의 JSON 및 JSONL은 커밋 `1bf89f8` 위에서 동결한 강의 CSV와 새 문항으로 얻은 관측치다.

## 측정 범위

- 평가 240문항은 독립 의도 80개의 표현 변형이다. 유형과 표현 수, 강의·교수 조합에 따른 분리, 정답 근거 ID와 채점용 표현은 `benchmark.json`에 기록했다.
- 모든 검색 실험은 같은 CSV 기반 312개 청크를 사용한다. Snowflake `snowflake-arctic-embed-l-v2.0` 스냅샷은 `ac6544c8a46e00af67e330e85a9028c66b8cfd9a`, Qwen `Qwen3-4B` 스냅샷은 `1cfa9a7208912126459214e8b04321603b3df60c`다. Qwen은 4비트 NF4로 RTX 3070에서 실행했다.
- RGL은 논문의 순위별 positive 그룹 목적을 고정 벡터의 저차원 잔차 어댑터에 적용했다. 원 논문의 전체 인코더 학습 환경과 차이가 있다. F1의 정답 라벨은 CSV 필드로 작성했다.
- 문항별 생성 추적에는 정답 근거 후보, 실제 입력 청크, 생성 텍스트, 채점 결과가 있다. LLM 판정은 동일 생성 모델로 측정한 보조 지표이며 사람 평가와 일치하는지 검증하지 않았다.

## 실행

저장소 루트의 PowerShell에서 실행한다. 모델 스냅샷 및 의존성이 설치된 로컬 환경을 사용한다. CUDA 모델은 앞 단계 종료 후 순서대로 실행한다. 재실행 시 기존 배열이나 체크포인트와 섞이지 않도록 새 경로를 지정한다. 동결된 `benchmark.json` 복사본을 사용해 기존 CSV 및 문항과의 일치를 검증한다.

```powershell
$python = '.\models\followup-runtime\Scripts\python.exe'
$runDir = '.\evaluation\runs\espresso-remeasurement-repeat'
$cacheDir = '.\models\espresso-remeasurement-repeat'
$frozen = '.\evaluation\runs\espresso-remeasurement-v1\benchmark.json'
New-Item -ItemType Directory -Path $runDir
Copy-Item -LiteralPath $frozen -Destination (Join-Path $runDir 'benchmark.json')
$embed = Join-Path $cacheDir 'embeddings.npz'
$checkpoints = Join-Path $cacheDir 'checkpoints'

& $python -B -u -X utf8 -m evaluation.espresso_study.retrieval --run $runDir --cache $embed
& $python -B -u -X utf8 -m evaluation.espresso_study.language --run $runDir --embeddings $embed --batch-size 8
& $python -B -u -X utf8 -m evaluation.espresso_study.training --run $runDir --embeddings $embed --checkpoints $checkpoints
& $python -B -u -X utf8 -m evaluation.espresso_study.analysis --run $runDir --embeddings $embed
& $python -B -u -X utf8 -m evaluation.espresso_study.generation --run $runDir --cache $cacheDir --batch-size 8
& $python -B -u -X utf8 -m evaluation.espresso_study.latency --run $runDir --cache $cacheDir --stage retrieval
& $python -B -u -X utf8 -m evaluation.espresso_study.latency --run $runDir --cache $cacheDir --stage language
& $python -B -u -X utf8 -m evaluation.espresso_study.report --run $runDir --output (Join-Path $runDir 'report.html')
```

성능 분석 스크립트는 오프라인 배치 실행이다. HTML의 지연 표는 예열한 모델을 따로 적재해 같은 표본 문항에서 측정한 단계의 합을 사용한다. 웹 API 요청 시간은 별도 지표다.
