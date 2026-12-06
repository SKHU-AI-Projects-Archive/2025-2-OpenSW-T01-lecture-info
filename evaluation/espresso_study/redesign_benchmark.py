"""Freeze new paired questions and derive evidence IDs from the source CSV."""

import argparse
import json
import operator
from pathlib import Path

from evaluation.espresso_study.benchmark import LEARNING, METHOD, RATING, compact, fact
from utils.course_catalog import MISSING_VALUES, load_course_rows
from utils.source_index import source_documents, source_sha


# Each row states the intended course, gold fields, and two independently worded questions.
LOOKUP = (
    (2, ((METHOD, '발표'),), '김학수의 디지털영상처리에서 과제 내용을 다른 학생들과 공유하는 방법은?', '이미지 가공 프로그램을 실습하는 김학수 수업에서 학생들은 자기 과제 내용을 어떤 활동으로 공유해?'),
    (4, ((LEARNING, '유니티', 'Unity'),), '임충규의 AR/VR시스템개발에서 소개하는 게임 엔진은?', '가상 세계와 현실 영상 위 콘텐츠를 만드는 임충규 강의에서 소개하는 게임 제작 엔진 이름이 궁금해.'),
    (5, ((METHOD, '30%'),), '노은하 운영체제에서 퀴즈와 과제를 합친 비중이 몇 퍼센트인가요?', '메모리를 관리하는 방법과 동시 실행을 다루는 노은하 수업은 퀴즈랑 과제를 합쳐 전체의 얼마야?'),
    (10, ((LEARNING, '멀티 스레드', '멀티스레드', 'multithread'),), '이승진의 네트워크 프로그래밍에서 여러 스레드로 작업을 나누는 구현 주제의 이름은 무엇인가요?', '자바로 컴퓨터끼리 연결하는 이승진 수업에서는 동시에 여러 실행 흐름을 처리하는 어떤 작업을 구현해?'),
    (12, ((LEARNING, 'MyBatis'),), '백엔드프레임워크 수업계획서에 ORM 기술로 이름이 붙은 My 계열 프레임워크는?', '자바 웹 서버를 깊게 다루는 이승진 강의에서 ORM 기술 중 My로 시작하는 도구가 뭐였지?'),
    (19, ((METHOD, '프로젝트'),), '임베디드시스템의 기말고사를 어떤 과제로 대체하나요?', '센서와 작은 회로 보드를 연결해 시스템을 구현하는 강의에서 마지막 필기시험 대신 무엇을 만들어 평가해?'),
    (20, ((LEARNING, 'EtherChannel'),), '인터넷보안에서 VLAN과 함께 배우는 스위치의 링크 묶기 기술 이름은?', '라우터 설정과 네트워크 자격증을 다루는 과목에서 스위치 링크를 한데 묶을 때 배우는 기술 이름을 알려줘.'),
    (41, ((METHOD, '80%'),), '박정식 컴퓨터네트워크의 교수강의 구성 비율은 몇 %인가요?', '박정식의 통신 프로토콜 계층을 살펴보는 수업에서 교수 설명이 전체 진행의 어느 정도를 차지해?'),
)

MULTI = (
    (4, ((LEARNING, 'Oculus SDK', 'OpenXR'), (METHOD, '40%')), 'AR/VR시스템개발에서 배우는 VR용 SDK나 API 한 가지와 실습 비율은?', '가상현실과 증강현실 콘텐츠를 직접 만드는 수업의 VR 개발 도구 하나와 실기로 배정된 비중을 함께 알려줘.'),
    (5, ((LEARNING, '스케줄링', '스케쥴링', 'scheduling'), (METHOD, '30%')), '운영체제의 프로세스 실행 순서 결정 주제와 퀴즈·과제 합계 비중을 알려줘.', '메모리와 여러 실행 흐름을 다루는 노은하 과목에서 어떤 순서로 실행할지 정하는 주제의 이름과 퀴즈·과제 합계 비율이 궁금해.'),
    (12, ((LEARNING, 'JPA'), (METHOD, '50%')), '백엔드프레임워크에서 J로 시작하는 자바 영속성 기술과 실습 비율을 알려주세요.', '서버 쪽 자바 웹앱 개발을 심화하는 수업에서 배우는 J로 시작하는 영속성 API와 직접 연습하는 시간 비중은?'),
    (16, ((LEARNING, 'Axios', '액시오스'), (METHOD, '50%')), '프론트엔드프레임워크에 나오는 통신 라이브러리와 강의 비율은 얼마인가요?', '브라우저 쪽 웹 화면을 타입스크립트로 만드는 과목의 통신용 도구 이름과 교수 설명의 비중을 알려줘.'),
    (19, ((LEARNING, '라즈베리파이', 'Raspberry Pi'), (METHOD, '프로젝트')), '임베디드시스템에서 아두이노 외에 다루는 보드와 기말 대체 평가 방식을 알려줘.', '센서 응용을 하드웨어로 짜는 과목에서 아두이노가 아닌 소형 컴퓨터 이름, 그리고 학기말 시험 대신 평가하는 작업은 뭐야?'),
    (22, ((LEARNING, '정보보호법'), (METHOD, 'LMS')), '정보보호개론에서 관련해 배우는 법 이름과 온라인 질의응답 시스템은?', '정보를 보호하기 위한 원리와 암호를 소개하는 수업에서 배우는 법 이름, 그리고 온라인으로 질문을 남기는 시스템은?'),
    (30, ((LEARNING, '데이터모델링', '데이터 모델링'), (METHOD, '50%')), '홍은지 데이터베이스에서 자료 구조를 설계하는 기법의 이름과 실습 비중은?', '관계형 저장소 관리와 접근 권한을 다루는 홍은지 수업에서 데이터 구조 설계 기법과 실기로 배정된 비율을 알려줘.'),
    (37, ((LEARNING, '인터럽트', 'interrupt'), (METHOD, '퀴즈')), '김학수 컴퓨터구조에서 다루는 실행 중단 신호의 이름과 단원별 이해도 확인 방법은?', '하드웨어 내부의 CPU와 메모리 연결을 배우는 김학수 수업에서 실행 중 끼어드는 신호를 어떻게 부르고 단원 이해는 뭘로 확인해?'),
)

COMPARISONS = (
    (5, 49, '운영체제와 머신러닝입문의 기록된 수강평 점수를 각각 적어줘.', '노은하의 실행 자원 관리 강의와 홍성준의 첫 예측 모델 제작 수업에서 들은 사람들이 남긴 평균 점수를 각각 알려줘.'),
    (10, 20, '이승진의 네트워크 프로그래밍과 이종현의 인터넷보안 평점은 각각 얼마인가요?', '이승진의 자바 소켓 통신 강의와 이종현의 라우터 설정 및 보안 자격 준비 과목이 수강생들에게 받은 점수를 따로 알려줘.'),
    (12, 30, '백엔드프레임워크와 홍은지 데이터베이스의 학생 평가 점수를 나란히 보여줘.', '이승진의 자바 웹 서버 기술 심화와 홍은지의 관계형 저장소 수업, 들은 학생들이 각각 몇 점을 줬어?'),
    (16, 34, '프론트엔드프레임워크와 C++프로그래밍의 평점은 각각 몇 점이야?', '타입스크립트로 웹 화면을 만드는 이승진 수업, 그리고 C 언어 다음으로 객체 지향 문법을 다루는 이하규 수업이 학생들에게 받은 점수를 각각 알려줘.'),
    (17, 19, '사물인터넷과 임베디드시스템의 별점을 강의별로 비교해줘.', '정인철의 연결 기기 소프트웨어 과목과 이종현의 센서 보드 시스템 제작 과목은 수강생 평가 점수가 각각 얼마야?'),
    (20, 22, '인터넷보안과 정보보호개론은 평점이 각각 얼마인가요?', '이종현 교수의 라우터 방화벽 실무 강의와 정보보호 관련 법을 다루는 입문 강의에서 학생들이 남긴 점수를 따로 알려줘.'),
    (34, 37, 'C++프로그래밍과 김학수 컴퓨터구조의 공개 평점을 각각 알려줘.', '이하규의 C 계열 객체 설계 과목, 김학수의 CPU와 기억 장치 구성 과목을 들은 학생들의 점수를 각각 적어줘.'),
    (41, 43, '컴퓨터네트워크와 서버구축및형상관리 강의의 평점을 비교해줘.', '박정식의 인터넷 프로토콜 계층 수업과 이승진의 서버 환경 관리 강의에 수강생이 매긴 점수를 각각 알려주세요.'),
)

NUMERIC = (
    ('소프트웨어전공', '전공선택', 'lt', 3, '소프트웨어전공 전공선택에서 평점 3점 미만인 강의 전부와 점수를 적어줘.', '소프트웨어를 전공하는 사람이 골라 들을 수 있는 강의 중 학생들이 매긴 점수가 3점에 못 미친 과목을 빠짐없이 점수와 함께 알려줘.'),
    ('정보통신공학전공', '전공선택', 'ge', 4.5, '정보통신공학전공 전공선택 중 평점 4.5 이상을 모두 강의명과 점수로 보여줘.', '정보통신 쪽 학과의 선택 과목 가운데 들은 학생 평가가 4.5보다 낮지 않은 수업을 하나도 빼지 말고 점수와 함께 찾아줘.'),
    ('인공지능전공', '전공선택', 'gt', 4, '인공지능전공 전공선택 중 평점 4점 초과 강의를 모두 점수와 함께 보여줘.', 'AI를 전공하는 학생이 골라 들을 수 있는 것 중 들은 사람들이 4점보다 후하게 준 과목과 그 점수가 있으면 전부 알려줘.'),
    ('소프트웨어융합전공', '전공선택', 'le', 4.25, '소프트웨어융합전공 전공선택 중 평점 4.25 이하인 강의는 모두 무엇이고 점수는?', '소프트웨어 융합 쪽 선택 수업에서 기록된 수강생 점수가 4.25를 넘지 않은 과목을 다 찾아 숫자도 같이 써줘.'),
    ('소프트웨어전공', '전공필수', 'ge', 4.3, '소프트웨어전공의 전공필수 중 별점 4.3 이상인 강의의 이름과 점수를 모두 알려줘.', '소프트웨어를 전공하려면 꼭 들어야 하는 과목 중 들은 학생들의 점수가 적어도 4.3인 수업을 빠짐없이, 수치까지 적어줘.'),
)

TEXT_LISTS = (
    ('컴퓨터공학전공', '전공선택', LEARNING, ('OpenXR',), '컴퓨터공학전공 전공선택 중 학습내용에 OpenXR이 수록된 과목을 모두 알려줘.', '컴공에서 골라 들을 수 있는 강의 중 개방형 XR API인 오픈엑스알을 배우는 수업 이름을 빠짐없이 찾아줘.'),
    ('인공지능전공', '전공선택', LEARNING, ('순환 신경망',), '인공지능전공 전공선택 중 학습내용에 순환 신경망이 있는 과목명 전부를 알려줘.', 'AI 쪽 선택 과목 가운데 시간 순서에 따라 상태를 되먹이는 RNN을 강의계획에 포함한 수업을 모두 찾아줘.'),
    ('정보통신공학전공', '전공선택', LEARNING, ('라즈베리파이', 'Raspberry Pi'), '정보통신공학전공 전공선택 중 라즈베리파이가 학습내용에 있는 과목명을 전부 알려줘.', '정보통신 쪽에서 골라 들을 수 있는 수업 중 라즈베리 파이 소형 컴퓨터를 학습하는 과목 이름을 모두 알고 싶어.'),
)

SCOPE_CHECK = (
    ('소프트웨어전공', '전공선택', 'ge', 4.6, '소프트웨어전공 전공선택 중 별점이 4.6 이상인 수업 전체를 점수와 같이 보여 주세요.', '소프트웨어 쪽 전공 선택 수업에서 수강평 숫자가 최소 4.6은 되는 과목 이름과 점수를 전부 써 줘.'),
    ('소프트웨어전공', '전공필수', 'lt', 4.4, '소프트웨어전공에서 필수로 지정된 수업 중 평점 4.4 미만에 해당하는 강의와 점수를 모두 적어줘.', '소프트웨어 전공자가 반드시 들어야 하는 것 가운데 받은 점수가 4.4에 못 닿는 강의를 점수와 함께 전부 알려줘.'),
    ('정보통신공학전공', '전공선택', 'le', 3, '정보통신공학전공 전공선택 중 수강평 점수가 3 이하인 강의 전체의 이름과 점수를 알려줘.', '통신공학 쪽에서 선택해 들을 수 있는 과목 중 수강생 점수가 3을 넘지 않는 수업과 점수를 빠뜨리지 말고 알려줘.'),
    ('인공지능전공', '전공필수', 'gt', 4.95, '인공지능전공 전공필수에서 평점이 4.95를 초과한 과목 전체와 점수를 알려 주세요.', 'AI 전공에서 필수로 들어야 할 수업 중 수강평 점수가 4.95보다 높은 걸 점수와 함께 하나도 빠짐없이 알려 줘.'),
    ('소프트웨어융합전공', '전공선택', 'eq', 5, '소프트웨어융합전공 전공선택 강의 중 평점이 정확히 5인 강의를 점수와 함께 모두 알려 주세요.', 'SW 융합의 선택 강의들 가운데 평점이 딱 5점인 것들을 빠짐없이 점수와 함께 알려 줘.'),
    ('컴퓨터공학전공', '전공선택', 'ge', 4, '컴퓨터공학전공 전공선택 중 기록된 평점이 4점 이상인 강의가 있으면 점수와 함께 모두 알려줘.', '컴공 쪽에서 선택할 수 있는 수업 중 들은 사람들 점수가 적어도 4인 과목을 점수까지 전부 알려 줘.'),
)


def build(*, scope_check=False):
    rows = load_course_rows()
    catalog = dict(rows)
    docs = {d.id: d for d in source_documents(rows)}
    result = []
    counts = {kind: 0 for kind in ('T1', 'T2', 'T3', 'T4')}

    def add(kind, questions, facts):
        counts[kind] += 1
        group = f'{kind}-{counts[kind]:02d}'
        for form, question in zip(('official', 'description'), questions, strict=True):
            title_present = any(compact(catalog[f['record']]['강의명']) in compact(question) for f in facts)
            for f in facts:
                assert any(compact(a) in compact(docs[f['passage']].page_content) for a in f['aliases']), f
            result.append({'id': f'{group}-{form}', 'group': group, 'type': kind, 'form': form,
                           'question': question, 'facts': facts, 'list_request': kind == 'T3',
                           'exact_title_present': title_present, 'entities': sorted({f['record'] for f in facts}),
                           'gold_passages': sorted({f['passage'] for f in facts}),
                           'gold_fields': sorted({f['field'] for f in facts})})

    for kind, tasks in (() if scope_check else (('T1', LOOKUP), ('T2', MULTI))):
        for key, specs, a, b in tasks:
            add(kind, (a, b), [fact(key, field, list(aliases)) for field, *aliases in specs])
    for first, second, a, b in (() if scope_check else COMPARISONS):
        add('T4', (a, b), [fact(key, RATING, [catalog[key][RATING]]) for key in (first, second)])
    for dept, category, op, value, a, b in (SCOPE_CHECK if scope_check else NUMERIC):
        match = getattr(operator, op)
        facts = [fact(key, RATING, [row[RATING]]) for key, row in rows if row['학과명'] == dept
                 and row['이수구분'] == category and row[RATING] not in MISSING_VALUES and match(float(row[RATING]), value)]
        add('T3', (a, b), facts)
    for dept, category, field, aliases, a, b in (() if scope_check else TEXT_LISTS):
        facts = [fact(key, field, [row['강의명']]) for key, row in rows if row['학과명'] == dept
                 and row['이수구분'] == category and any(compact(alias) in compact(row[field]) for alias in aliases)]
        assert facts
        add('T3', (a, b), facts)
    assert len({row['question'] for row in result}) == (12 if scope_check else 64)
    assert counts == ({'T1': 0, 'T2': 0, 'T3': 6, 'T4': 0} if scope_check else dict.fromkeys(counts, 8))
    assert not any(row['exact_title_present'] for row in result if row['form'] == 'description')
    return {'source_sha256': source_sha(), 'test': sorted(result, key=lambda item: item['id'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope-check', action='store_true')
    args = parser.parse_args()
    benchmark = build(scope_check=args.scope_check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(benchmark, out, ensure_ascii=False, indent=2)
        out.write('\n')
