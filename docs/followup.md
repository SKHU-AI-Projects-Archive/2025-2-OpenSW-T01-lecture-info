# 강의 RAG 후속 연구

[인수인계](handoff.md)의 진단 계획을 이어서 실행했다. 기존 [24문항 진단 기준선](../evaluation/runs/baseline-v1/judgments.json)과 새 [80문항 비교 평가셋](../evaluation/holdout-v1.json)은 목적이 다르다. 24문항은 기존 실패 경로와 개선 후보를 진단하고, 80문항은 같은 질문에 대한 기존 버전과 개선 버전의 응답을 비교한다.

## 후속 재설계 · 설명형 질문과 근거 누락

초기 80문항의 첫 개선 실행은 76문항을 CSV 조회로 처리했다. 이 결과만으로는 설명형 질의에서 검색기가 정답 강의를 찾는지 평가하기 어려웠다. 후속 240문항에서 정답 강의명이 없을 때 Dense Recall@10은 79.2%였고, 강의명이 있는 문항은 97.6%였다. 여러 사실을 요구하는 질문에서는 일부 근거가 검색되더라도 답이 불완전할 수 있다. 조건 목록은 전체 후보를 검사해야 누락 여부를 판단할 수 있다. [240문항 재측정](../evaluation/runs/espresso-remeasurement-v1/report.html)

재설계는 원문 질의를 유지하고, 질문과 정답 근거 쌍으로 학습한 어댑터를 검색 점수 계산에 적용했다. 비교 질문에서는 각 대상을 별도로 조회하며, 강의·교수 조합과 요청 필드별로 근거를 배정한다. 평점·전공·이수구분이 확인되는 전체 목록은 해당 CSV 범위를 전수 검사한다. 내용 판단이 필요한 목록은 강의계획서를 근거로 답한다. [구현과 문제 해결 과정](../evaluation/runs/research-redesign-v2/report.html) · [파인튜닝 재현과 학습 그래프](../evaluation/runs/research-redesign-v2/fine-tuning.html)

새 64문항에서는 완전 정답이 Dense **36/64**, 검색기만 학습한 비교 조건 **40/64**, 전체 재설계 **51/64**였다. 검색기 학습 비교의 Recall@10은 **76.9% → 87.6%**, 정답 강의명이 없는 문항의 전체 재설계 완전 정답은 **17/40 → 29/40**이었다. 범위 검증을 확인하기 위해 별도로 만든 평점 목록 12문항은 전부 맞혔다. 주 평가는 범위 오류 수정 후 같은 문항으로 다시 채점했고, 개발셋 최고점인 2에포크 체크포인트는 근거 검색까지 비교했다. [주 평가 지표](../evaluation/runs/research-redesign-v2/metrics.json) · [별도 평점 목록 지표](../evaluation/runs/research-redesign-scope-check/metrics.json) · [근거 누락 분석](../evaluation/runs/research-redesign-v2/fine-tuning.html#retrieval-gaps)

## 1. 질문과 생성 조건을 고정한 근거 비교

Qwen3-4B 리비전, 4비트 설정, 질문, 기존 프롬프트, 탐욕 디코딩 설정을 고정하고 모델에 전달할 문맥만 바꿨다. 실제 문맥은 기준선 실행 로그에서 그대로 읽었다. [실험 입력과 원문 답변](../evaluation/runs/counterfactual-v1.jsonl)

| 문항 | 전달한 문맥 | 관찰 결과 |
|---|---|---|
| REC-03 | 실제 검색 결과 | 정답 과목 2개가 빠졌고 모델은 0건으로 답했다. |
| REC-03 | 정답 과목 1개 | 처음에는 0건이라고 답하고, 뒤에서는 머신러닝입문 5.0점을 제시했다. |
| REC-03 | 원본에서 확인한 전체 범위 | 머신러닝입문과 데이터사이언스입문을 모두 5.0점으로 제시했다. |
| REC-04 | 실제 검색 결과 | 0건이라는 결론은 원본과 일치했다. 전체 후보의 평점 상태는 문맥에 없었다. |
| REC-04 | 원본에서 확인한 전체 범위 | 8개 전공선택 강의의 기록 상태를 바탕으로 0건이라고 답했다. |

## 2. 후보 선정 방식 비교

조건부 추천과 전체 목록의 진단 12문항에 기존 Qwen과 프롬프트를 적용했다. 기존 인덱스의 상위 10개 청크에서 고른 강의, 상위 40개에서 강의·교수별로 중복을 줄여 고른 최대 6개 후보, 그리고 전공·이수구분·평점 조건을 검증할 수 있는 경우 CSV 범위를 직접 조회한 방식을 비교했다. 세 방식 모두 선정한 후보의 근거를 같은 CSV에서 가져왔다. 기존에 보고한 **6/23**은 과거 실행에서 실제 모델에 전달된 최종 문맥의 수치다. [후보별 문맥과 답변](../evaluation/runs/holdout-v1-followup/candidate-diagnostics.jsonl)

| 후보 선정 | 필수 사실 확보 | 조건부 추천 성공 | 전체 목록 성공 |
|---|---:|---:|---:|
| 상위 10개 청크의 강의에 CSV 근거 보충 | 9/23 | 1/6 | 0/6 |
| 상위 40개에서 강의·교수 단위 후보 선정 | 10/23 | 1/6 | 0/6 |
| 검증 가능한 범위에 CSV 직접 조회 적용 | 23/23 | 2/6 | 4/6 |

CSV 직접 조회로 근거를 모두 확보해도 기존 생성기는 일부 문항에서 틀렸다. REC-03에서는 두 정답의 5.0점을 보여준 뒤에도 0건이라고 결론 내렸고, LST-02에서는 요청과 달리 같은 과목을 두 번 제시했다. 개선 버전은 확인 가능한 조건과 목록 단위를 코드로 적용한다. [후보 실험 채점표](../evaluation/runs/candidate-diagnostics-judgments.json)

## 3. 답변과 인덱스 개선

- 정확한 강의·교수와 전공·이수구분·평점은 원본 카탈로그에서 확인한다. 수록된 평점과 미수록 평점을 구별하고, 요일·분반·학기 같은 필드가 없으면 확인 가능한 부분과 함께 자료의 한계를 답한다.
- 후기와 서술형 정보는 해당 강의·교수의 근거를 모델에 전달한다. 벡터 검색이 필요한 질문은 청크를 가져온 뒤 강의·교수 단위로 후보를 묶어 같은 강의의 청크가 후보를 차지하는 정도를 줄인다.
- CSV의 행과 필드 경계를 그대로 사용해 별도 Chroma 인덱스를 만들었다. 기존 인덱스의 강의·교수 메타데이터 조합은 54개였고, 새 인덱스의 52개 조합은 원본과 일치했다. 기존의 추가 조합 두 개는 디지털영상처리 교수명에 학습내용과 수업방식이 붙어 생겼다. 전체 후기 줄은 **34/118 → 118/118**, 데이터베이스 후기 줄은 **2/24 → 24/24**였다. 기존 인덱스의 원문 확인에는 공백을 정규화했고, 새 인덱스는 줄별 본문을 직접 대조했다. [인덱스 검증 기록](../evaluation/runs/holdout-v1-followup/index-audit.json)

## 4. 새 80문항의 전후 비교

교수 조회·강의평가·조건부 추천·전체 목록 각 20문항을 실행했다. 답변 가능 48문항, 부분 가능 16문항, 답변 불가 16문항이다. 실행 전에 문항과 원본 레코드, 정답 집합, 정보가 없는 항목을 기록했다. 두 실행은 같은 원본·평가셋 해시, RTX 3070, Python 3.12.16, PyTorch 2.11.0+cu128, Qwen 4비트 및 같은 모델 리비전을 사용했다. [기존 실행](../evaluation/runs/holdout-v1-baseline) · [개선 실행](../evaluation/runs/holdout-v1-followup)

| 평가 항목 | 기존 | 첫 개선 | 같은 문항으로 수정 후 확인 |
|---|---:|---:|---:|
| 전체 문항 성공 | 34/80 (42.5%) | 76/80 (95.0%) | 78/80 (97.5%) |
| 교수 조회 | 17/20 | 19/20 | 20/20 |
| 강의평가 | 13/20 | 18/20 | 18/20 |
| 조건부 추천 | 3/20 | 19/20 | 20/20 |
| 전체 목록 | 1/20 | 20/20 | 20/20 |
| 자료 제한에 적절히 대응 | 13/32 | 32/32 | 32/32 |
| 전체 답변 가능 문항에서 과잉 보류 | 1/48 | 0/48 | 0/48 |
| 근거 없는 주장을 포함한 응답 | 44/80 | 2/80 | 1/80 |

첫 개선 커밋은 **43ccb6b**다. 실패에서 성공으로 바뀐 문항은 43개, 성공에서 실패로 바뀐 문항은 1개였다. 첫 개선 실행에서는 76문항을 원본 CSV 조회로 답했고, 후기 4문항은 Qwen으로 답했다. [첫 전후 채점표](../evaluation/runs/holdout-v1-comparison.json) · [응답 대조 기록](../evaluation/runs/holdout-v1-audit.json)

채점기는 이름·점수·목록·보류 표현을 확인한다. 다른 후보를 단순 비교한 경우, 답변이 스스로 모순되는 경우, 원본에 없는 사실을 단정한 경우 등은 응답과 근거를 대조해 판정 이유를 남겼다. 검증 대상 전체가 문맥에 없는 상태에서 0건을 단정하면 오답으로 판정했다.

### 수정 후 회귀 확인

첫 실행에서 확인한 ‘4점을 초과’와 ‘담당 교수 이름만’의 해석 오류를 수정해 같은 80문항을 다시 실행했다. 기존 버전과 비교해 44문항이 실패에서 성공으로 바뀌었다. 후기 번호를 나눠서 제공한 별도 실험은 77/80이었다. 반환된 후기 번호와 인용이 어긋나는 사례를 확인한 뒤, 최종 실행에는 첫 개선에서 사용한 후기 근거 구성과 수정된 조건 조회를 적용했다. [후기 번호 실험](../evaluation/runs/holdout-v1-review-trial-comparison.json) · [수정 후 채점표](../evaluation/runs/holdout-v1-final-comparison.json) · [수정 후 답변 원문](../evaluation/runs/holdout-v1-final/traces.jsonl)

수정 후에도 후기 2문항이 실패했다. H-REV-11은 오라클 SQL을 맞혔지만 서로 다른 후기를 한 인용으로 합쳤다. H-REV-12는 원문에 ‘스트림’이 있었는데도 답으로 ‘자바 기본기’를 지목했다. FastAPI에서 화면, 강의 목록 52개, 조건 조회·이름만 표시·자료 제한·후기·서술형 검색을 포함한 대표 채팅 9건을 확인했다. [웹 API 검증 기록](../evaluation/runs/followup-api-smoke.json)

8GB GPU에서 서술형 API를 검증할 때 CUDA 오류가 발생했다. 운영 경로에서 검색 임베딩은 CPU, 답변 생성은 GPU를 사용하도록 구성했다. 답변 지시를 간결하게 하고 서술형 벡터 검색의 생성 한도를 256토큰으로 조정했다. 위 80문항은 원본 조회와 해당 강의의 후기 생성 경로로 처리됐으며, 벡터 검색은 API에서 별도로 검증했다.

이번 성능은 같은 CSV의 52개 강의·교수 조합과 이 문항 구성에서 관찰한 결과다. 질문과 개선 규칙을 설계할 때 같은 원본 자료를 사용했다. 일부 문항은 진단셋과 동일한 조건이나 정답 집합을 새로운 표현으로 묻는다. 요일·분반·학기별 개설 여부는 별도의 자료가 필요한 항목이다.

## 5. 포트폴리오

[2페이지 PDF](../output/pdf/lecture-rag-portfolio.pdf)는 기존 기준선, 근거 비교 사례, 개선 내용, 새 문항의 전후 결과를 담는다. [PDF 생성 스크립트](../evaluation/build_portfolio.py)

## 재현

모델 캐시와 패키지 설정은 [기존 환경 설정](handoff.md#다른-pc에서-시작하기)을 사용한다. 두 비교 실행에는 같은 가상환경을 사용한다. 다음 명령에서는 이 작업에서 사용한 가상환경 경로와 새 출력 이름을 예시로 들었다.

~~~powershell
$python = '.\models\followup-runtime\Scripts\python.exe'
& $python -B -X utf8 .\evaluation\cache_baseline_models.py --check
& $python -B -X utf8 .\evaluation\holdout.py
& $python -B -u -X utf8 -m utils.source_index --output .\models\course-index-replay
& $python -B -u -X utf8 .\evaluation\run_counterfactual.py --output .\evaluation\runs\counterfactual-replay.jsonl
& $python -B -u -X utf8 .\evaluation\run_baseline.py --dataset .\evaluation\holdout-v1.json --output .\evaluation\runs\holdout-baseline-replay
& $python -B -u -X utf8 .\evaluation\run_followup.py --index .\models\course-index-replay --output .\evaluation\runs\holdout-followup-replay --diagnostics
~~~

출력은 기존 실행과 겹치지 않는 경로를 사용한다. 채점기는 두 실행의 모델·패키지·데이터 해시를 확인한다. 새 답변도 동일한 기준으로 검토한 뒤 채점기에 판정 파일을 전달할 수 있다.

~~~powershell
& $python -B -X utf8 .\evaluation\holdout.py --baseline .\evaluation\runs\holdout-v1-baseline\traces.jsonl --followup .\evaluation\runs\holdout-v1-followup\traces.jsonl --audit .\evaluation\runs\holdout-v1-audit.json --output .\evaluation\runs\holdout-v1-comparison.json
~~~

개선 서버는 기본으로 새 인덱스가 있는 경우 이를 사용한다. 별도 인덱스를 사용하려면 서버를 시작하기 전에 경로를 지정한다.

~~~powershell
$env:HF_HUB_CACHE = (Resolve-Path .\models).Path
$env:HF_HUB_OFFLINE = '1'
$env:LECTURE_INDEX_DIR = (Resolve-Path .\models\course-index-replay).Path
& $python -B -X utf8 -m uvicorn api_server:app --host 127.0.0.1 --port 8000
~~~
