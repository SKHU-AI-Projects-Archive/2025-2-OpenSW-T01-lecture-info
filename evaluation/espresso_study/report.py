"""Render the research measurements and their scope into a standalone Korean report."""

import argparse
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np

from evaluation.espresso_study.benchmark import ROOT


METHODS = {
    "NoRAG": "검색 없음", "B0": "Dense", "E1": "엔티티 Top-1", "E2": "엔티티 Top-3",
    "E3": "적응형 엔티티", "F1": "정답 라벨 + CL", "F2": "의사 라벨 + CL",
    "F3": "의사 라벨 + Groupwise", "F4": "의사 라벨 + RGL",
    "NoFilter": "필터 없음", "OracleFilter": "정답 필드 필터", "K3": "고정 K=3",
    "K5": "고정 K=5", "K15": "고정 K=15", "DynamicK": "동적 K", "NoMerge": "병합 없음",
}
FORMS = {"official": "공식 표현", "alias": "별칭 표현", "description": "설명형 표현"}
TYPES = {"T1": "단일 사실", "T2": "복수 사실", "T3": "조건 목록", "T4": "강의 비교"}


def pct(value):
    rounded = (Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded}%"


def num(value):
    return f"{value:,.2f}"


def label(key):
    return f"{key} · {METHODS[key]}" if key in ("B0", "E1", "E2", "E3", "F1", "F2", "F3", "F4") else METHODS[key]


def table(headers, rows):
    heading = "".join(f'<th scope="col">{escape(str(col))}</th>' for col in headers)
    body = "".join("<tr>" + "".join(f'<{"th" if i == 0 else "td"}>{escape(str(col))}</{"th" if i == 0 else "td"}>'
                                   for i, col in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(title, series):
    rows = "".join(f'<div class="bar"><span>{escape(name)}</span><meter min="0" max="1" value="{value:.6f}" '
                   f'aria-label="{escape(name)}">{pct(value)}</meter><strong>{pct(value)}</strong></div>'
                   for name, value in series)
    return f'<figure><figcaption>{escape(title)}</figcaption>{rows}</figure>'


def section(title, *blocks):
    return f'<section><h2>{escape(title)}</h2>{"".join(blocks)}</section>'


def para(text):
    return f"<p>{escape(text)}</p>"


def saved(run, name):
    return json.loads((run / f"{name}.json").read_text(encoding="utf-8"))


def retrieval_sections(data, retrieval, trained, audit, error_traces):
    models = {key: retrieval["methods"][key] for key in ("B0", "E1", "E2", "E3")} | trained["models"]
    metrics = ("H@1", "H@3", "H@5", "H@10", "R@3", "R@5", "R@10", "MRR")
    baseline, target = (models[key]["overall"]["R@10"] for key in ("B0", "F4"))
    overall = section("검색 성능과 구성요소 비교",
        para(f"평가 240문항에서 B0 Recall@10은 {pct(baseline)}, F4는 {pct(target)}로 "
             f"{(target - baseline) * 100:+.1f}%p, 상대 변화 {(target / baseline - 1) * 100:+.1f}%였습니다. "
             "Recall은 정답 근거 중 검색에 포함된 비율을 문항별로 계산한 평균입니다. "
             "Hit는 정답 근거를 하나 이상 찾은 문항의 비율이고 MRR은 첫 정답 근거 순위의 역수 평균입니다."),
        chart("Recall@10 · 전체 240문항", [(label(k), v["overall"]["R@10"]) for k, v in models.items()]),
        table(("검색기", *metrics), [[label(k), *(pct(v["overall"][m]) for m in metrics)] for k, v in models.items()]))
    breakdown = section("질문 유형과 표현 변화",
        chart("Dense Recall@10 · 표현별 80문항",
              [(name, models["B0"]["form"][key]["R@10"]) for key, name in FORMS.items()]),
        table(("검색기", *TYPES.values(), *FORMS.values()),
              [[label(k), *(pct(v["type"][t]["R@10"]) for t in TYPES),
                *(pct(v["form"][s]["R@10"]) for s in FORMS)] for k, v in models.items()]),
        para("각 유형은 60문항, 표현별로는 80문항입니다. 위 표의 지표는 Recall@10입니다."),
        table(("표현", "문항", "정답 강의명 포함", "정답 교수명 포함"),
              [[FORMS[k], v["questions"], v["has_gold_title_substring"], v["has_gold_professor_substring"]]
               for k, v in audit["test_surface_forms"].items()]),
        table(("정답 강의명", "문항", "B0 R@10", "E1 R@10", "E3 R@10", "F1 R@10", "F4 R@10"),
              [[{"present": "포함", "absent": "없음"}[k], v["count"], *(pct(v[m]) for m in ("B0", "E1", "E3", "F1", "F4"))]
               for k, v in audit["literal_title_subgroups"].items()]),
        para("공식 표현 중 조건 목록 문제는 학과명과 이수구분으로 대상을 지정합니다. "
             "공백·기호를 정규화해 정답 중 강의명 또는 교수명이 하나라도 들어 있으면 포함에 집계했습니다. "
             "강의명 포함 여부로 나눈 표의 각 그룹은 질문 유형 구성이 서로 다릅니다."),
        table(("B0 대비", "Recall@10 차이", "의도 80개 기준 95% 구간", "개선 / 동일 / 하락"),
            [[label(k), f'{v["R@10_mean_delta"] * 100:+.2f}%p',
              " ~ ".join(f"{100 * bound:+.2f}%p" for bound in v["cluster_bootstrap_ci95"]),
              " / ".join(str(sum(form[transition] for form in v["test_phrase_transitions"].values()))
                         for transition in ("improved", "unchanged", "regressed"))]
             for k, v in audit["paired_intervals_R@10"].items()]),
        para("같은 의도의 표현 세 개를 함께 뽑는 짝지은 부트스트랩을 4,000회 실행했습니다. "
             "구간은 정해진 평가 문항 구성을 기준으로 읽어야 합니다."))
    threshold = retrieval["frozen_dev_threshold"]
    entity = section("엔티티 후보 수와 임계값",
        para(f"최상위 엔티티가 정답 중 하나였던 문항은 {retrieval['top1_any_gold']}/{retrieval['top1_test_total']}개였습니다. "
             f"적응형 임계값 {threshold.split('_')[-1]}을 개발 28문항의 Recall@10으로 선택하고 평가에서는 고정했습니다. "
             "유사도 Top-10을 온도 0.05로 softmax한 뒤 누적 확률이 기준에 닿는 만큼 후보를 추가했습니다."),
        table(("임계값", "평균 후보 수", "개발 R@10", "평가 R@10", "평가 H@3", "평가 R@5", "평가 P@5"),
            [[k.split("_")[-1], num(v["selected_average"]), pct(retrieval["dev"][k]["R@10"]),
              *(pct(v["overall"][m]) for m in ("R@10", "H@3", "R@5", "P@5"))]
             for k, v in retrieval["methods"].items() if k.startswith("adaptive_")]),
        table(("검색기", "Top-1 엔티티 정답 H@3 / R@10", "Top-1 엔티티 오답 H@3 / R@10", "전체 H@3"),
            [[label(k), *(f'{pct(models[k]["top1_correctness"][t]["H@3"])} / '
                           f'{pct(models[k]["top1_correctness"][t]["R@10"])} (n={models[k]["top1_correctness"][t]["count"]})'
                           for t in ("correct", "incorrect")), pct(models[k]["overall"]["H@3"])] for k in ("E1", "E2", "E3")]))
    errors = {"all_gold": "모든 정답 근거 확보", "partial_multi_passage": "정답 근거 일부 누락",
              "right_course_wrong_field": "강의·교수 일치, 필드 불일치",
              "right_title_wrong_professor": "강의명 일치, 교수 불일치", "gold_course_absent": "정답 강의 없음"}
    by_id = {row["id"]: row for row in data["test"]}
    selected_examples = []
    for outcome in ("gold_course_absent", "all_gold"):
        for row in error_traces:
            if len(selected_examples) >= 4:
                break
            case = by_id[row["id"]]
            base, altered = row["errors"]["B0"], row["errors"]["F4"]
            if row["form"] == "description" and altered == outcome and base != altered:
                selected_examples.append([case["id"], case["question"], errors[base], errors[altered]])
                if sum(example[-1] == errors[outcome] for example in selected_examples) == 2:
                    break
    failures = section("검색 오류",
        table(("Top-10 결과", *audit["errors"]),
              [[name, *(counts.get(k, 0) for counts in audit["errors"].values())] for k, name in errors.items()]),
        table(("문항 ID", "설명형 질문 예시", "B0 Top-10", "F4 Top-10"), selected_examples),
        para("각 문항은 한 범주에 집계했습니다. 유형, 표현, 오류 이름은 문항별 오류 로그에서 확인할 수 있습니다."))
    scope = section("평가 대상과 재현 조건",
        para(f"원문의 실험 설계를 새 평가셋으로 실행했습니다. 동결한 테스트는 {len(data['test'])}문항으로 "
             f"네 유형에 20개 의도씩 배치했고, 각 의도를 세 표현으로 작성했습니다. "
             f"훈련 {len(data['train'])}문항, 개발 {len(data['dev'])}문항, 평가 {len(data['test'])}문항 사이의 "
             "정답 강의·교수 쌍은 서로 겹치지 않습니다. 전체 검색 색인은 세 구간에 공통입니다. "
             "훈련·개발은 공식 강의명과 교수명으로 작성한 템플릿을 썼고, 세 표현의 균형은 평가 구간에 적용했습니다."),
        para(f"강의 CSV {retrieval['entities']}개 레코드에서 같은 규칙으로 만든 {retrieval['corpus_passages']}개 청크를 검색했습니다. "
             "이 기준선은 동일한 CSV를 벡터화한 Snowflake Dense 검색입니다. 과거 서버의 TXT 색인 결과는 직접 비교 범위 밖입니다. "
             "자료에는 연구 설계와 예시 수치만 있어, 원본 질문·채점 로그·학습 체크포인트는 새로 만든 실험과 연결할 수 없었습니다."),
        para("생성·질의 분석·의사 라벨 재정렬·판정에는 로컬 Qwen3-4B NF4를 썼습니다. "
             "학습은 Snowflake 벡터를 고정하고 rank-24 잔차 어댑터 두 개를 8 epoch 학습했습니다. "
             "질문은 강의 자료에서 작성한 통제 문항이고, 실서비스 사용 로그에 대한 검증은 별도입니다."),
        para(f"평가셋 SHA-256 {retrieval['benchmark_sha256']}"))
    return (scope, overall, breakdown, entity, failures)


def training_sections(dataset, analyzer, pseudo, trained, grouping):
    fields = section("질의 분석기의 필드 분류",
        table(("유형 또는 표현", "문항", "완전 일치", "Precision", "Recall", "F1"),
            [[name, analyzer[k]["count"], *(pct(analyzer[k][m]) for m in ("exact", "precision", "recall", "F1"))]
             for k, name in {"overall": "전체", **TYPES, **FORMS}.items()]),
        para(f"파싱 실패 {analyzer['parse_failures']}건. 질문이 요청한 본문 필드를 대상으로 문항별 지표를 평균했습니다."))
    slots = 3 * len(dataset["train"])
    unavoidable = slots - sum(len(case["gold_passages"]) for case in dataset["train"])
    noisy = trained["models"]["F4"]["training_positives_wrong"]
    labels = section("의사 라벨 품질과 학습 방식",
        table(("개발 라벨 생성", "P@1", "P@3", "정답 포함률 @3", "정답 포함률 @5"),
            [[k, *(pct(v[m]) for m in ("P@1", "P@3", "gold_coverage@3", "gold_coverage@5"))]
             for k, v in pseudo["validation"].items()]),
        para(f"라벨 품질은 개발 28문항의 CSV 정답과 비교했습니다. "
             f"Qwen 파싱 실패 시 BM25로 복귀한 경우는 훈련·개발 합계 {pseudo['parse_failures']}/{pseudo['count']}건입니다. "
             "BM25는 훈련·개발 기준 답변도 입력으로 써서 후보를 만들고, Dense 라벨 비교는 질문 단독 검색을 사용했습니다."),
        table(("학습법", "훈련 문항", "삽입된 오답 positive 수", "학습 및 점수 계산, 초"),
            [[label(k), v["training_samples"], v["training_positives_wrong"], num(v["seconds_train_and_score"])]
             for k, v in trained["models"].items()]),
        para("F1에는 CSV 정답을 최대 2개, F2–F4에는 재정렬 의사 라벨을 3개씩 넣었습니다. "
             "순수 손실 함수 비교는 아래의 같은 M 내 행을 기준으로 볼 수 있습니다."),
        para(f"훈련 문항마다 정답 근거가 1–2개여서 3개씩 채울 때 최소 {unavoidable}/{slots}개가 정답 집합 밖으로 나갑니다. "
             f"실제 의사 라벨에서는 {noisy}/{slots}개가 정답 집합 밖이었습니다."),
        table(("의사 라벨 M", "CL H@3", "Groupwise H@3", "RGL H@3"),
            [[k, *(pct(v[method]["H@3"]) for method in ("cl", "group", "rgl"))]
             for k, v in grouping["pseudo_positives_M"].items()]),
        table(("오답 라벨 주입", "CL R@5", "Groupwise R@5", "RGL R@5"),
            [[pct(float(ratio)), *(f'{pct(v[m]["R@5_mean"])} ± {100 * v[m]["R@5_sd"]:.2f}%p'
                                  for m in ("cl", "group", "rgl"))]
             for ratio, v in grouping["controlled_clean_M2_noise"].items()]),
        para("오답 주입은 정답이 두 개 있는 훈련 문항의 슬롯을 실제 BM25 오답으로 대체했습니다. "
             "수치는 학습 시드 3개의 평균 ± 표본 표준편차입니다. "
             "RGL은 상위 1개, 상위 2개, 상위 3개로 이어지는 그룹을 순위 순으로 학습합니다."),
        '<p><a href="https://ojs.aaai.org/index.php/AAAI/article/view/33300">ESPRESSO 원 논문 · AAAI</a></p>')
    return fields, labels


def paired_answer(traces, data):
    groups = {question["id"]: question["group"] for question in data["test"]}
    by_method = {}
    for row in traces:
        by_method.setdefault(row["method"], {})[row["id"]] = int(row["complete"])
    rng = np.random.default_rng(991)
    bootstrap = rng.integers(0, len(set(groups.values())), (4000, len(set(groups.values()))))
    comparisons = []
    for method in ("NoRAG", "E3", "F4"):
        base, compared = by_method["B0"], by_method[method]
        assert set(compared) == set(base) == set(groups)
        diffs = {}
        for key, group in groups.items():
            diffs.setdefault(group, []).append(compared[key] - base[key])
        means = np.array([np.mean(values) for values in diffs.values()])
        lo, hi = np.quantile(means[bootstrap].mean(axis=1), [0.025, .975])
        comparisons.append([label(method), f'{means.mean() * 100:+.2f}%p', f'{lo * 100:+.2f}%p ~ {hi * 100:+.2f}%p'])
    return table(("Dense 대비 조건", "정답률 차이", "의도 80개 기준 95% 구간"), comparisons)


def answer_sections(context, answers, judge, latency, audit, traces, dataset):
    main = answers["all_240"]
    generation = section("생성 답변의 완전 정답률",
        para("같은 생성 모델과 프롬프트를 썼습니다. 필요한 사실을 전부 찾고, 목록 문항에서 채점 대상 밖 강의가 "
             "검출되지 않은 답을 완전 정답으로 집계했습니다. 부분 정답에는 필수 사실 일치율을 함께 표시했습니다. "
             "규칙 채점은 표기 변형을 일부 허용하며 자유 문장에 대한 사실 검증은 LLM 판정 지표로 따로 제공합니다."),
        chart("완전 정답률 · 전체 240문항", [(label(k), v["question_accuracy"]) for k, v in main.items()]),
        table(("검색기", "전체 240", "사실 일치율", *TYPES.values(), *FORMS.values()),
            [[label(k), f'{round(v["question_accuracy"] * v["count"])}/{v["count"]} ({pct(v["question_accuracy"])})',
              pct(v["fact_match_rate"]), *(pct(answers["types_240"][t][k]["question_accuracy"]) for t in TYPES),
              *(pct(answers["forms_240"][f][k]["question_accuracy"]) for f in FORMS)] for k, v in main.items()]),
        paired_answer(traces, dataset),
        para(f"전체 응답과 요소별 비교에 고유 입력 {answers['unique_generated_prompts']:,}개를 사용했습니다. "
             f"생성 상한은 {answers['prompt_token_cap']}토큰이었습니다. 요소별 비교 및 LLM 판정은 유형별 12개, "
             "표현별 16개를 배정한 공통 48문항입니다. F1과 F2는 검색 성능 평가까지 수행했습니다."))

    def context_compare(keys, grade_key, names):
        grade = answers[grade_key]
        return table(("조건", "평균 K", "근거 Recall", "근거 Precision", "입력 청크", "입력 토큰", "문서 묶음", "완전 정답 (48)"),
            [[names[k], num(context[k]["retrieved_count"]), pct(context[k]["gold_recall_in_context"]),
              pct(context[k]["context_precision"]), num(context[k]["context_chunks"]), num(context[k]["context_tokens"]),
              num(context[k]["context_units"]), pct(grade[k]["question_accuracy"])] for k in keys])

    ablation = section("필드 필터, 검색 깊이, 강의 문서 병합",
        para("컨텍스트 지표는 평가 240문항 전수, 답변 정답률은 48문항 표본입니다. 필터 결과가 비어 있으면 "
             "검색 후보를 그대로 전달합니다. 정답 필드 필터는 필드명만 제공받아 이미 검색된 문서에 적용했습니다."),
        context_compare(("NoFilter", "B0", "OracleFilter"), "field_filter_48",
                        {**METHODS, "B0": "예측 필드 필터"}),
        para("검색 깊이는 필터와 병합 조건을 고정하고 비교했습니다. 동적 K는 질의 분석 출력값을 1–15로 제한했습니다."),
        context_compare(("K3", "K5", "B0", "K15", "DynamicK"), "retrieval_depth_48",
                        {**METHODS, "B0": "고정 K=10"}),
        table(("검색 깊이", "평균 K", "미리 계산한 점수의 Top-K 선택 시간, ms/문항"),
            [[key, num(v["mean_k"]), f'{v["median_ms_per_query_rank_only"]:.4f}']
             for key, v in audit["topk_cpu_benchmark"].items()]),
        context_compare(("NoMerge", "B0"), "merge_48", {**METHODS, "B0": "강의·교수 묶기"}),
        para("병합 조건은 같은 강의·교수의 청크를 연속으로 배치합니다. 청크 본문은 유지하므로 토큰 수 변화가 작을 수 있습니다."))

    def linked_value(metric):
        return f'{pct(metric["question_accuracy"])} (n={metric["count"]})' if metric["count"] else "—"

    sample_ids = set(answers["ablation_questions"])

    def answer_correlation(method):
        rows = [r for r in traces if r["method"] == method and r["id"] in sample_ids]
        recall, correct = [[row[metric] for row in rows] for metric in ("gold_recall_at_retrieval", "complete")]
        if len(set(recall)) < 2 or len(set(correct)) < 2:
            return "—"
        return num(np.corrcoef(recall, correct)[0, 1])

    def judge_overall(metrics):
        values = [metrics[m] for m in ("correctness", "completeness", "relevance", "faithfulness") if m in metrics]
        return num(np.mean(values)) if values else "—"

    link = section("검색 근거와 생성 품질의 관계",
        table(("검색기", "48문항 R@10", "48문항 정답률", "정답률과 R@10 상관 r", "컨텍스트에 정답 전체", "컨텍스트에 정답 일부·전체 누락"),
            [[label(k), pct(v["retrieval_recall_at_10"]["recall"]),
              pct(answers["retriever_comparison_48"][k]["question_accuracy"]), answer_correlation(k), linked_value(v["all_gold_in_context"]),
              linked_value(v["some_gold_missing_from_context"])] for k, v in answers["retrieval_answer_link_48"].items()]),
        para("같은 48문항에서 정답 근거 보유 여부와 답변 채점을 비교했습니다. 아래 항목은 생성에 쓴 모델과 같은 "
             "체크포인트가 질문, 정답 기준, 입력 근거, 모델 답변을 보고 매긴 점수입니다. 정확성·완전성·관련성·충실도는 "
             "1–5점 척도입니다. 근거 문서가 없는 조건의 충실도와 근거 없는 주장 비율은 공란으로 표시했습니다."),
        table(("검색기", "유효 / 요청", "정확성", "완전성", "관련성", "충실도", "평균", "근거 없는 주장 포함"),
            [[label(k), f'{v["parsed"]["count"]}/{v["parsed"]["count"] + v["invalid"]}',
              *(num(v["parsed"][metric]) if metric in v["parsed"] else "—"
                for metric in ("correctness", "completeness", "relevance", "faithfulness")),
              judge_overall(v["parsed"]),
              pct(v["parsed"]["unsupported"]) if "unsupported" in v["parsed"] else "—"] for k, v in judge.items()]),
        para("LLM 판정은 자동 보조 지표입니다. 유효 JSON만 분모에 포함했습니다. 같은 48문항에서 Dense의 "
             "완전 정답률과 LLM 정확성 평균은 서로 다른 척도이며, 생성 모델을 그대로 판정에 사용했습니다. "
             "독립적인 사람 판정은 측정 범위 밖입니다."))

    efficiency = section("효율성과 성능·비용 비교",
        para(f"지연은 같은 {latency['count_per_method']}문항을 RTX 3070에서 한 번에 하나씩 실행한 중앙값입니다. "
             "검색과 생성 모델은 각각 메모리에 올린 상태에서 별도로 실행했습니다. 합산은 같은 문항의 측정 단계 합계이며 "
             "HTTP, 모델 적재, 토큰화, 컨텍스트 준비 및 요청 대기 시간은 포함하지 않습니다."),
        table(("조건", "질의 분석 s", "질의 임베딩 s", "엔티티 선택 s", "확장 임베딩 s", "문서 점수·정렬 s",
               "생성 s", "측정 단계 합계 s", "평균 입력 토큰"),
              [[label(k), *(f'{v[m]:.4f}' for m in ("query_analyzer", "query_embedding", "entity_search", "expanded_embedding",
                                                   "passage_rank", "generation", "measured_stage_sum")),
                num(context[k]["context_tokens"])] for k, v in latency["median"].items()]),
        para("표 아래 생성 시간은 원실험 배치 시간의 문항당 평균입니다. 단일 요청 시간과 수치의 의미가 다릅니다."),
        table(("조건", "검색된 정답 근거 Recall", "컨텍스트 근거 Recall", "입력 토큰", "48문항 정답률", "배치 문항당 생성 s"),
            [[label(k) if k in ("E3", "F4") else {**METHODS, "B0": "고정 K=10"}[k],
              pct(context[k]["gold_recall_at_retrieval"]), pct(context[k]["gold_recall_in_context"]), num(context[k]["context_tokens"]),
              pct(v["question_accuracy"]), num(v["seconds_per_batch_item"])]
             for k, v in (answers["retrieval_depth_48"] | {k: answers["retriever_comparison_48"][k] for k in ("E3", "F4")}).items()]))
    return generation, ablation, link, efficiency


def conclusion(retrieval, trained, analyzer, context, answers):
    base = retrieval["methods"]["B0"]["overall"]["R@10"]
    f4 = trained["models"]["F4"]["overall"]["R@10"]
    f1 = trained["models"]["F1"]["overall"]["R@10"]
    e3 = retrieval["methods"]["E3"]["overall"]["R@10"]
    b0_answers = answers["all_240"]["B0"]["question_accuracy"]
    f4_answers = answers["all_240"]["F4"]["question_accuracy"]
    off = retrieval["methods"]["B0"]["form"]["official"]["R@10"]
    desc = retrieval["methods"]["B0"]["form"]["description"]["R@10"]
    filter_48 = answers["field_filter_48"]
    list_accuracy = answers["types_240"]["T3"]["B0"]["question_accuracy"]
    return section("연구 질문별 결과",
        table(("질문", "정량 결과"), [
            ("공식 강의명이 빠진 표현도 검색하는가?", f"Dense R@10 공식 표현 {pct(off)}, 설명형 {pct(desc)}"),
            ("적응형 엔티티가 검색 Recall을 높이는가?", f"B0 {pct(base)} → E3 {pct(e3)}"),
            ("RGL 학습이 Dense를 넘는가?", f"B0 {pct(base)} → F4 {pct(f4)}"),
            ("CSV 정답 라벨을 쓰면 검색이 개선되는가?", f"B0 {pct(base)} → F1 {pct(f1)}"),
            ("질의 필터가 필요 필드를 구분하는가?", f"완전 일치 {pct(analyzer['overall']['exact'])}, F1 {pct(analyzer['overall']['F1'])}"),
            ("예측 필터가 전달되는 근거 비율을 바꾸는가?", f"정밀도 {pct(context['NoFilter']['context_precision'])} → {pct(context['B0']['context_precision'])}, "
             f"Recall {pct(context['NoFilter']['gold_recall_in_context'])} → {pct(context['B0']['gold_recall_in_context'])}"),
            ("예측 필터가 완전 정답률을 바꾸는가?",
             f"48문항에서 필터 없음 {pct(filter_48['NoFilter']['question_accuracy'])}, 예측 {pct(filter_48['B0']['question_accuracy'])}, "
             f"정답 필드 {pct(filter_48['OracleFilter']['question_accuracy'])}"),
            ("RGL이 생성 정확도를 높이는가?", f"완전 정답 B0 {pct(b0_answers)} → F4 {pct(f4_answers)}"),
            ("조건을 만족하는 강의를 모두 찾는가?", f"Dense 조건 목록 60문항 완전 정답 {pct(list_accuracy)}"),
        ]))


STYLE = """
* {box-sizing: border-box}
body {margin: 2rem auto; max-width: 76rem; padding: 0 1.2rem; color: #172234; background: #fcfdff;
      font: 1rem/1.65 system-ui, 'Malgun Gothic', sans-serif}
h1 {font-size: 2rem; margin-bottom: 1.5rem}
h2 {font-size: 1.35rem; border-bottom: 1px solid #becbd9; padding-bottom: .3rem}
section {margin: 2.2rem 0}
p {max-width: 68rem; overflow-wrap: anywhere}
table {border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums}
.table {overflow-x: auto; margin: .8rem 0 1.2rem}
th,td {padding: .45rem .6rem; text-align: right; border: 1px solid #d3dce6}
th:first-child {text-align: left}
thead {background: #e9f1fa}
tbody tr:nth-child(even) {background: #f2f6fa}
figure {margin: 1rem 0; max-width: 50rem}
figcaption {font-weight: 700; margin-bottom: .6rem}
.bar {display: grid; grid-template-columns: minmax(9rem, 13rem) minmax(4rem, 1fr) 4rem; gap: .75rem; align-items: center}
meter {width: 100%; height: 1.1rem; accent-color: #365e90}
meter::-webkit-meter-optimum-value {background: #365e90}
@media print {body {margin: 0; max-width: none} table {font-size: .75rem} figure {break-inside: avoid}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dataset, retrieval, trained, audit, analyzer, pseudo, grouping, context, answers, judge, latency = (
        saved(args.run, k) for k in ("benchmark", "retrieval-metrics", "training-metrics", "audit-metrics",
                                    "analyzer-metrics", "pseudo-label-metrics", "grouping-and-noise", "context-metrics",
                                    "answer-metrics", "judge-metrics", "latency-metrics"))
    with (args.run / "answer-traces.jsonl").open(encoding="utf-8") as entries:
        traces = [json.loads(line) for line in entries]
    with (args.run / "retrieval-errors.jsonl").open(encoding="utf-8") as entries:
        error_traces = [json.loads(line) for line in entries]
    chapters = [conclusion(retrieval, trained, analyzer, context, answers),
                *retrieval_sections(dataset, retrieval, trained, audit, error_traces),
                *training_sections(dataset, analyzer, pseudo, trained, grouping),
                *answer_sections(context, answers, judge, latency, audit, traces, dataset)]
    title = "후속 연구 재측정 · 강의 검색과 답변 생성"
    root = quote(Path(os.path.relpath(args.run.resolve(), args.output.resolve().parent)).as_posix())
    note = ROOT / "docs" / "research-notes" / "후속 연구.md"
    source_note = quote(Path(os.path.relpath(note, args.output.resolve().parent)).as_posix())
    basis = section("재현 자료",
        f'<p><a href="{source_note}">후속 연구 원문</a> · ' + " · ".join(f'<a href="{root}/{path}">{name}</a>' for name, path in (
            ("동결 평가 문항과 정답", "benchmark.json"), ("검색 순위", "passage-ranking.jsonl"),
            ("학습 검색 순위", "trained-rankings.jsonl"), ("질의 분석", "analyzer.jsonl"),
            ("의사 라벨", "pseudo-labels.jsonl"), ("생성 답변", "answer-traces.jsonl"),
            ("자동 판정", "judge-traces.jsonl"), ("재현 명령", "README.md"))) + "</p>")
    html = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style></head>'
            f'<body><main><h1>{title}</h1>{"".join(chapters)}{basis}</main></body></html>\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
