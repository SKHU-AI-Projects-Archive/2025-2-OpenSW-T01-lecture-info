"""Render the frozen redesign experiment and comparison as a standalone HTML file."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation.espresso_study.report import STYLE, chart, para, pct, section, table


NAMES = {'Dense': 'Dense', 'Clean': '정답 라벨 대조 학습', 'Redesign': '새 근거 검색'}
COHORTS = {'all': '전체', 'semantic_questions': '평점 조건 목록을 뺀 문항',
           'description': '설명형', 'no_exact_title': '정답 강의명 없음', 'T1': '단일 사실',
           'T2': '복수 사실', 'T3': '조건 목록 전체', 'numeric_list': '평점 조건 목록',
           'text_list': '서술 조건 목록', 'T4': '강의 비교'}


def problem_definition():
    return section('1. 문제 정의',
        para('사용자는 강의명이나 교수명을 정확히 모르는 상태에서도 수업의 내용, 진행 방식, 평점 등을 묻습니다. '
             '챗봇은 질문이 가리키는 강의와 요청한 정보 항목을 파악하고, 수록 자료에서 근거를 찾아 답해야 합니다. '
             '비교 질문에서는 강의별 사실을 서로 바꾸지 않고 연결해야 하고, 전체 목록 질문에서는 조건을 만족하는 강의를 빠짐없이 반환해야 합니다.'),
        table(('질문 유형', '완전한 답변의 요건', '실패의 예'), [
            ('강의 하나의 사실', '대상 강의에 해당하는 요청 정보를 제시', '같은 교수의 다른 강의에서 정보를 가져옴'),
            ('한 강의의 복수 사실', '요청한 정보 항목을 모두 제시', '학습내용을 답했지만 실습 비율을 빠뜨림'),
            ('조건을 만족하는 전체 목록', '정답 집합과 일치하는 목록을 반환하고 실제로 0건일 때 이를 명시',
             '상위 검색 결과의 일부를 보고 전체 목록이나 0건을 단정함'),
            ('여러 강의 비교', '각 강의의 필수 사실을 해당 강의에 연결', '두 강의 중 하나의 근거만 찾거나 점수를 뒤바꿈'),
        ]),
        para('평가 단위는 문항입니다. 근거의 관련성은 Recall@10과 생성에 실제로 전달한 근거의 Recall로 확인합니다. '
             '사용자가 원한 결과를 얻었는지는 완전 정답률로 확인합니다. 이름을 직접 쓴 질문과 같은 뜻을 설명한 질문을 함께 평가하고, '
             '평점만 보는 목록과 강의계획서 문맥을 해석해야 하는 목록의 성능을 따로 확인합니다.'))


def initial_findings(run):
    prior = run.parent / 'espresso-remeasurement-v1'
    retrieval = json.loads((prior / 'retrieval-metrics.json').read_text(encoding='utf-8'))['methods']
    analyzer = json.loads((prior / 'analyzer-metrics.json').read_text(encoding='utf-8'))['overall']
    wrong = json.loads((prior / 'training-metrics.json').read_text(encoding='utf-8'))['models']['F4']['training_positives_wrong']
    groups = json.loads((prior / 'audit-metrics.json').read_text(encoding='utf-8'))['literal_title_subgroups']
    old = {key: retrieval[key]['overall']['R@10'] for key in ('B0', 'E3')}
    return section('2. 기존 방식에서 확인한 원인',
        table(('실패 지점', '앞선 240문항에서 확인한 증거', '설계에 반영한 판단'), [
            ('강의명 표기에 대한 민감도',
             f'Dense R@10은 정답 강의명 포함 {pct(groups["present"]["B0"])} ({groups["present"]["count"]}문항), '
             f'미포함 {pct(groups["absent"]["B0"])} ({groups["absent"]["count"]}문항)',
             '평가에 설명형 질문을 넣고 이름 일치는 여러 검색 신호 중 하나로 사용'),
            ('추정 강의 후보의 일괄 확장', f'원문 Dense R@10 {pct(old["B0"])} → 적응형 후보를 질의에 붙인 방식 {pct(old["E3"])}',
             '원문 검색을 유지하고, 비교 대상이나 강의 후보는 추가 근거를 찾고 묶는 데 사용'),
            ('고정 개수의 의사 정답', f'의사 정답 324개 중 {wrong}개가 출처로 검증한 정답 근거 집합 밖',
             '문항별로 실제 확인된 정답 개수를 쓰고, 학습 손실은 같은 근거에서 비교'),
            ('질의 분석 결과를 필터로 사용', f'필드 Recall {pct(analyzer["recall"])}, 완전 일치 {pct(analyzer["exact"])}',
             '요청 필드에 자리를 배정하고, 전수 조회에 들어갈 조건은 질문 원문에서 별도로 확인'),
        ]),
        para('문서 유사도는 관련 근거를 찾는 데 쓰입니다. 목록의 완전성을 확인하려면 먼저 조회 대상의 범위가 정해지고, '
             '범위 안의 모든 후보에 같은 조건을 적용해야 합니다. 유사도 순위가 높아도 이 절차가 빠지면 전체 목록을 증명할 수 없습니다.'),
        '<p><a href="../espresso-remeasurement-v1/report.html">앞선 240문항 재측정</a> · '
        '<a href="../../../docs/research-notes/%ED%9B%84%EC%86%8D%20%EC%97%B0%EA%B5%AC.md">후속 연구 설계 원문</a></p>')


def solution_design(overall, metrics):
    return section('3. 해결 방안과 설계 근거',
        para('원래 아이디어의 중심은 질문이 필요로 하는 강의와 근거를 골라 여러 문단을 함께 활용하는 것입니다. '
             '이를 질의 해석, 관련도 학습, 강의·교수 단위 근거 배정, 답변 검증의 네 단계로 구현했습니다.'),
        table(('단계', '처리 방식', '해결하려는 문제'), [
            ('질의 해석', '질문에서 필요한 정보 항목과 비교 대상, 목록의 범위를 추출합니다. 비교 대상은 질문에서 확인할 수 있는 문구를 사용합니다.',
             '질문에 없던 강의명을 추정해 검색 방향을 놓치는 일을 줄입니다.'),
            ('검증된 근거로 검색기 학습', '원문 질문과 CSV에서 확인한 문단을 연결해 고정 임베딩 위의 어댑터를 학습합니다. 문항마다 확인된 정답 수를 사용합니다.',
             '고정 개수로 채우면서 관련 없는 문단을 정답으로 학습하는 일을 줄입니다.'),
            ('강의·교수별 근거 배정', '원문 질문으로 기본 검색을 하고 비교 질문은 대상별로 추가 검색합니다. 같은 강의 근거를 묶고 요청 필드가 들어갈 자리를 배정합니다.',
             '한 강의나 한 정보 필드가 입력을 채워 다른 필수 근거가 빠지는 일을 줄입니다.'),
            ('평점 목록의 전수 조회', '지원되는 학과·이수구분과 점수 및 비교 방향을 질문에서 확인한 뒤 CSV 전체의 해당 범위를 검사합니다. 수록 점수로 조건을 판정합니다.',
             '목록 누락과 잘못된 0건 판정을 줄입니다.'),
            ('서술 조건의 근거 검색과 생성', '강의계획서 문단을 검색해 답합니다. 후보 범위를 일부만 검색한 경우 생성 입력에 전체 목록을 단정하지 말라는 지시를 넣습니다.',
             '내용 해석이 필요한 질문을 다루고, 검색으로 확인한 범위를 사용자에게 넘겨줍니다.'),
        ]),
        table(('새 방식이 사용한 경로', '문항'), list(overall['Redesign']['routes'].items())),
        para(f'같은 정답 라벨, 원문 질의, 평가셋에서 문단 대조 학습은 R@10 {pct(overall["Clean"]["R@10"])}, '
             f'순위별 그룹 학습(RGL)은 {pct(metrics["clean_rgl_query_only_R@10"])}였습니다. '
             '이 비교에서 검색 점수가 높았던 대조 학습 어댑터를 현재 후보에 사용했습니다. '
             '강의별 후보는 답변에 필요한 여러 근거를 배정하는 데 활용합니다.'))


def failure_analysis(run, groups):
    cases = {case['id']: case for case in json.loads((run / 'benchmark.json').read_text(encoding='utf-8'))['test']}
    with (run / 'traces.jsonl').open(encoding='utf-8') as file:
        failures = Counter(
            'all_evidence' if set(cases[row['id']]['gold_passages']).issubset(row['evidence']) else 'missing_evidence'
            for row in map(json.loads, file) if row['method'] == 'Redesign' and not row['complete']
        )
    retrieval_audit = ('<p><a href="fine-tuning.html#retrieval-gaps">검색기가 놓친 강의와 문단 · 8에포크와 2에포크 대조</a></p>'
                       if (run / 'retrieval-audit.json').is_file() else '')
    return section('7. 남은 문제와 해결 순서',
        para(f'새 방식의 오답 {sum(failures.values())}문항 중 {failures["all_evidence"]}문항은 정답 근거가 모두 입력에 있었고, '
             f'{failures["missing_evidence"]}문항은 정답 근거가 일부 또는 전부 빠졌습니다. '
             '필요한 근거를 더 확보하는 문제와 이미 확보한 근거를 답변에 정확히 반영하는 문제가 함께 남았습니다.'),
        table(('우선 과제', '실제 사례', '해결 방안과 확인 방법'), [
            ('답변의 근거 일치 확인',
             'T3-07 설명형에서 심층신경망의 RNN 근거를 확보했지만, 답변은 근거가 없는 강화학습도 목록에 추가했습니다.',
             '목록 항목마다 강의 ID와 근거 문장을 연결하고 검증을 통과한 항목만 출력합니다. 과잉 포함률과 누락률을 함께 측정합니다.'),
            ('설명형 비교 대상의 누락 방지',
             'T4-01 설명형에서 두 대상이 추출됐지만 검색 모드가 비교로 판정되지 않아 머신러닝입문의 평점 근거가 빠졌습니다.',
             '두 대상과 공통 요청 항목이 확인되면 대상별 근거를 각각 확보합니다. 확신이 낮으면 비교 대상의 의미를 짧게 확인합니다. 설명형 비교에서 양쪽 근거 확보율을 다시 잽니다.'),
            ('단일 질문의 정확도와 문맥 길이 관리',
             f'단일 사실은 Dense {groups["T1"]["Dense"]["correct"]}/16 → 새 방식 {groups["T1"]["Redesign"]["correct"]}/16. '
             f'평균 입력 문맥은 {groups["all"]["Dense"]["avg_context_tokens"]:.0f} → {groups["all"]["Redesign"]["avg_context_tokens"]:.0f}토큰.',
             '대상과 필드가 뚜렷한 단일 질문은 해당 근거를 우선 전달하고, 제품명과 수치의 표기를 출처에서 확인합니다. 정확도와 문맥 길이 및 응답 시간을 함께 비교합니다.'),
        ]),
        para('운영 적용 전에는 이 수정에 사용한 문항과 별도로 사용자 표현을 수집해 평가셋을 고정합니다. '
             '실제 운영 모드와 동일 질문으로 비교하고, 단일 사실 및 설명형 비교의 회귀와 목록의 과잉 포함을 각각 확인합니다.'),
        retrieval_audit)


def build(run):
    metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    groups = metrics['groups']
    overall = groups['all']
    raw_counts = {method: group['correct'] / group['n'] for method, group in overall.items()}
    overlap = json.loads((run / 'training.json').read_text(encoding='utf-8'))['train_record_overlap_by_type']
    prior_run = run.parent / 'research-redesign-v1'
    scope_run = run.parent / 'research-redesign-scope-check'

    def ci(key):
        item = metrics['paired_deltas'][key]
        lo, hi = item['cluster_ci95']
        return f'{item["delta"] * 100:+.1f}%p (의도 단위 95% 구간 {lo * 100:+.1f}~{hi * 100:+.1f}%p)'

    protocol = section('4. 검증 설계와 채점 기준',
        para('네 유형마다 질문 의도 8개와 같은 뜻의 표현 두 개를 작성했습니다. 총 64문항 중 설명형 32문항에는 정답 강의명이 들어 있지 않습니다. '
             '정답과 근거 문단을 CSV에서 먼저 확정했습니다. 정답이 없는 조건 목록은 실제 대상 범위를 검사해 0건 여부를 확인했습니다.'),
        table(('비교 조건', '이 비교로 확인할 수 있는 것'), [
            ('Dense', '같은 CSV에서 기존 Dense 검색과 질의 분석·필터의 기준 성능'),
            ('정답 라벨 대조 학습', '같은 질의 분석, 필터와 생성기를 사용했을 때 검색기 학습의 효과'),
            ('새 근거 검색', '검색기 학습, 근거 배정과 조건에 따른 답변 경로를 함께 적용했을 때의 실용 성능'),
        ]),
        para('Recall@10은 첫 10개 근거에 정답 근거가 들어간 비율을 문항별로 구한 평균입니다. '
             '정답 근거가 0개인 문항은 Recall 계산에서 제외하고 완전 정답률에는 포함합니다. '
             '완전 정답은 필수 사실을 모두 맞혀야 하며, 조건 목록은 잘못 포함한 강의가 없어야 합니다. '
             '비교 질문은 각 사실이 올바른 강의에 연결돼야 합니다. 같은 의도의 표현은 신뢰구간을 계산할 때 함께 추출했습니다.'))
    overview = section('5. 측정 결과',
        chart('필수 사실을 전부 맞힌 답변 비율', [(NAMES[method], value) for method, value in raw_counts.items()]),
        table(('방식', '완전 정답', 'Recall@10', '실제 입력 근거 Recall', '평균 컨텍스트 토큰'),
              [[NAMES[key], f'{v["correct"]}/{v["n"]} · {pct(raw_counts[key])}', pct(v['R@10']),
                pct(v['context_recall']), v['avg_context_tokens']] for key, v in overall.items()]),
        para(f'새 방식과 Dense의 차이는 완전 정답률 {ci("complete")}, Recall@10 {ci("recall")}였습니다. '
             '평점 전수 조회에서 확보한 근거도 Recall 집계에 들어갑니다.'),
        para(f'평점 목록을 뺀 문항의 완전 정답은 Dense {groups["semantic_questions"]["Dense"]["correct"]}/54 → '
             f'새 방식 {groups["semantic_questions"]["Redesign"]["correct"]}/54였습니다. '
             '전체 향상 폭에는 평점 목록의 효과가 함께 들어 있으므로, 서술형 검색의 개선 폭은 이 수치와 유형별 결과를 함께 봐야 합니다.'))
    breakdown = section('질문별 완전 정답',
        table(('질문 유형', *NAMES.values()), [[title, *(f'{v["correct"]}/{v["n"]} ({pct(v["correct"] / v["n"])})'
                                                       for v in groups[key].values())] for key, title in COHORTS.items() if key in groups]))
    scope = ''
    if run != prior_run and (prior_run / 'metrics.json').is_file() and (scope_run / 'metrics.json').is_file():
        initial = json.loads((prior_run / 'metrics.json').read_text(encoding='utf-8'))['groups']['numeric_list']['Redesign']
        checked = json.loads((scope_run / 'metrics.json').read_text(encoding='utf-8'))['groups']['all']
        current = groups['numeric_list']['Redesign']
        scope = section('6. 오류를 발견하고 수정한 사례',
            para('초기 실행에서 질의 분석기가 전공필수와 전공선택을 누락해 다른 범위를 확정하는 경우가 있었습니다. '
                 '학과와 이수구분, 숫자와 비교 방향을 질문에서 검증한 경우 전수 조회합니다. '
                 '다른 필터가 섞이거나 해당 조건을 확인할 수 없는 질문은 서술형 검색으로 처리합니다.'),
            table(('질문과 기록', '수정한 내용과 결과'), [
                ('T3-03 공식형 · 인공지능전공 전공선택 중 평점 4점 초과인 강의 전체',
                 '초기 새 방식은 전공선택 조건을 놓쳐 전공필수인 머신러닝입문과 데이터사이언스입문을 포함했습니다. 수정 후에는 해당 범위를 모두 확인해 0건을 반환했습니다.'),
                ('T4-01 공식형 · 운영체제와 머신러닝입문의 평점 비교',
                 'Dense의 생성 입력에는 머신러닝입문 평점만 있었습니다. 새 방식은 두 강의의 평점 근거를 입력해 운영체제 4.4점, 머신러닝입문 5.0점을 각각 반환했습니다.'),
            ]),
            table(('평점 조건', '초기 새 방식', '수정한 새 방식'),
                  [('처음 64문항 중 10문항에서 재측정', f'{initial["correct"]}/{initial["n"]}',
                    f'{current["correct"]}/{current["n"]}')]),
            table(('수정 전에 고정한 별도 평점 목록 12문항', '완전 정답', '설명'),
                  [[NAMES[key], f'{value["correct"]}/{value["n"]}', '공식 표현과 변형 각 6문항']
                   for key, value in checked.items()]),
            '<p><a href="../research-redesign-v1/metrics.json">초기 성능</a> · '
            '<a href="../research-redesign-scope-check/benchmark.json">별도 평점 목록 문항</a> · '
            '<a href="../research-redesign-scope-check/traces.jsonl">별도 평점 목록 답변</a></p>')
    limits = section('8. 결과 해석의 범위와 재현 자료',
        para('세 방식의 생성에는 동일한 로컬 Qwen3-4B 모델과 같은 답변 지시를 사용했습니다. '
             '규칙 채점은 동의어 및 숫자를 허용하며 독립적인 사람 평가나 실사용 질문 통계는 포함하지 않습니다. '
             f'고유 생성 입력은 {metrics["unique_generated_prompts"]}개입니다.'),
        para('주 평가 64문항은 범위 오류를 고친 후 다시 채점했습니다. 별도 12문항은 해당 수정의 평점 목록 검증용입니다. '
             'Dense는 동일 CSV를 사용한 통제 검색 기준선이며 운영 모드 전체 성능은 별도 비교가 필요합니다.'),
        para('답변 사례 검토 중 “해당 강의는 없습니다”와 같은 일반적인 0건 답변이 오답 처리되는 것을 발견했습니다. '
             '학과명에 포함된 문자열도 다른 강의명으로 잘못 집계됐습니다. 두 오류를 채점기에서 수정하고 저장된 응답을 전 조건에 다시 채점했습니다. '
             '정답인 0건 답변에 전체 범위의 검증이 있었는지는 입력 근거와 조회 경로에서 별도로 확인할 수 있습니다.'),
        para(f'단일·복수 사실 및 비교 질문의 정답 강의·교수 레코드는 기존 학습 레코드와 겹치지 않습니다. '
             f'조건 목록은 전체 카탈로그를 조회하는 문제라 결과에 학습 레코드 {len(overlap["T3"])}개가 포함됩니다.'),
        para(f'동결 평가셋 SHA-256 {metrics["benchmark_sha256"]}'),
        '<p><a href="benchmark.json">평가 문항과 정답</a> · <a href="plans.json">질문 해석</a> · '
        '<a href="traces.jsonl">문항별 답변 및 근거</a> · <a href="metrics.json">집계와 신뢰구간</a> · '
        '<a href="README.md">재현 명령</a>'
        + (' · <a href="api-smoke.json">API 확인</a>' if (run / 'api-smoke.json').is_file() else '') + '</p>')
    title = '강의 안내 챗봇 재설계 · 문제 정의와 해결 방안'
    contents = (problem_definition(), initial_findings(run), solution_design(overall, metrics), protocol, overview,
                breakdown, scope, failure_analysis(run, groups), limits)
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style></head>'
            f'<body><main><h1>{title}</h1>{"".join(contents)}</main></body></html>\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    (args.run / 'report.html').write_text(build(args.run), encoding='utf-8')
