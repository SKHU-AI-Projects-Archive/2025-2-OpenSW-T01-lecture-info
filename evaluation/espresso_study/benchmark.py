"""Build a course-passage benchmark for the follow-up research notes."""

import argparse
import hashlib
import json
import operator
import re
from collections import Counter
from pathlib import Path

from utils.course_catalog import COURSE_DATA, load_course_rows
from utils.source_index import source_documents

ROOT = COURSE_DATA.parents[1]
NOTE = "후속 연구/후속 연구 4020b30c8a19806a9040c5e6fd98e848.md"
RATING, LEARNING, METHOD = "별점", "학습내용", "수업진행방식"
FORMS = ("official", "alias", "description")

# record, unofficial title, description, learning question/fact, teaching question/fact
SUBJECTS = [
    (2, "김학수 교수님 영상처리", "김학수 교수님 영상 응용 만드는 수업",
     "어떤 영상 처리 라이브러리를 쓰나요", ["OpenCV"], "매 장이 끝난 뒤 어떤 과제를 하나요", ["실습과제"]),
    (4, "AR·VR 시스템", "임충규 교수님 증강·가상현실 만드는 수업",
     "AR 개발에 쓰는 도구 중 V로 시작하는 것은 무엇인가요", ["Vuforia"], "강의 비중이 얼마인가요", ["60%"]),
    (5, "OS", "노은하 교수님 프로세스와 메모리를 다루는 수업",
     "프로세스가 서로 자원을 기다리는 현상도 배우나요? 그 주제 이름은 무엇인가요", ["교착상태"], "강의 비중이 얼마인가요", ["70%"]),
    (8, "시스템 분석설계", "문성현 교수님 시스템 개발 생명 주기를 다루는 수업",
     "과목에서 다루는 개발 과정의 주기 이름은 무엇인가요", ["시스템 개발 생명 주기", "시스템 개발 생명주기"],
     "객체지향 설계에 쓰는 표준 언어는 무엇인가요", ["UML"]),
    (10, "이승진 교수님 자바 네트워크", "이승진 교수님 소켓 통신을 구현하는 수업",
     "웹 통신에 쓰는 프로토콜 중 무엇을 배우나요", ["HTTP"], "배운 내용을 어떤 종류의 실습으로 응용하나요", ["구현 실습"]),
    (12, "백엔드 프레임워크", "이승진 교수님 자바 웹 서버 프레임워크 수업",
     "스프링 기반 웹 프레임워크의 이름은 무엇인가요", ["Spring Web MVC", "스프링 웹 MVC"], "실습 비중이 얼마인가요", ["50%"]),
    (16, "프런트엔드 프레임워크", "이승진 교수님 타입스크립트 기반 프런트엔드 수업",
     "리액트 외에 Next 계열의 어떤 프레임워크를 배우나요", ["Next.js", "NextJS", "넥스트"], "실습 비중이 얼마인가요", ["50%"]),
    (17, "IoT", "정인철 교수님 연결 기기를 프로그래밍하는 수업",
     "실습에 사용하는 싱글보드 컴퓨터는 무엇인가요", ["라즈베리파이", "Raspberry Pi"],
     "이론 설명 뒤 학생들이 하는 활동은 무엇인가요", ["실습"]),
    (19, "임베디드 시스템", "이종현 교수님 센서를 하드웨어로 구현하는 수업",
     "프로젝트에 사용하는 마이크로컨트롤러 보드는 무엇인가요", ["아두이노", "Arduino"],
     "중간고사는 어떤 방식인가요", ["필답고사", "필답 시험"]),
    (20, "인터넷 보안", "이종현 교수님 CCNA용 네트워크 기초 수업",
     "스위치에 구축하는 가상 LAN 기술은 무엇인가요", ["VLAN"], "질의응답의 비중이 얼마인가요", ["20%"]),
    (22, "정보 보호 개론", "이종현 교수님 정보보호법도 다루는 입문 수업",
     "암호를 다루는 분야를 무엇이라고 하나요", ["암호학"], "질의응답에 어떤 온라인 시스템을 쓰나요", ["LMS"]),
    (23, "딥 뉴럴 네트워크", "곽승우 교수님 딥러닝 신경망 모델을 다루는 수업",
     "오토인코더 외에 생성 모델로 무엇을 배우나요", ["GAN", "생성적 적대 신경망"],
     "매주 부여하는 과제는 어떤 종류인가요", ["프로그래밍 과제", "코딩 과제"]),
    (25, "AI 수학", "곽승우 교수님 AI가 작동하는 수학 원리를 배우는 수업",
     "수학 이론을 구현할 때 사용하는 언어는 무엇인가요", ["파이썬", "Python"],
     "수업에 가져오라고 권하는 준비물의 종류는 무엇인가요", ["필기구", "노트", "패드"]),
    (29, "자바 프로그래밍", "김선형 교수님 HTML 태그와 웹 표준을 다루는 전공탐색 수업",
     "스타일 시트는 어느 버전을 배우나요", ["CSS3"], "실습에서 어떤 결과물을 직접 제작하나요", ["웹 페이지", "웹페이지"]),
    (30, "DB", "홍은지 교수님 관계형 DB를 다루는 수업",
     "기초 질의 언어로 무엇을 배우나요", ["SQL"], "퀴즈가 얼마나 자주 진행되나요", ["매주", "주마다"]),
    (34, "C플플 프로그래밍", "이하규 교수님 C 계열 언어를 배우는 수업",
     "수업에서 어떤 프로그래밍 패러다임을 익히나요", ["객체지향", "객체 지향"],
     "학습내용을 활용하는 과제가 얼마나 자주 나오나요", ["매주", "주마다"]),
    (37, "김학수 교수님 컴퓨터 구조", "김학수 교수님 컴퓨터 하드웨어의 내부 구성을 다루는 수업",
     "중앙처리장치의 약자는 무엇인가요", ["CPU"], "단원마다 이해도를 확인하는 방법은 무엇인가요", ["퀴즈"]),
    (41, "컴퓨터 네트워크", "박정식 교수님 네트워크 계층 모델을 다루는 수업",
     "어떤 프로토콜 스택의 구성과 동작 원리를 배우나요", ["TCP/IP", "TCP IP"],
     "연습 문제 풀이 비중이 얼마인가요", ["10%"]),
    (49, "ML 입문", "홍성준 교수님 예측 모델을 처음 구현하는 수업",
     "텐서플로 외에 어떤 머신러닝 라이브러리를 배우나요", ["사이킷런", "scikit-learn", "sklearn"],
     "실습과 별도로 수업 중 어떤 예제 검토를 병행하나요", ["예제 코드 리뷰", "코드 리뷰"]),
    (52, "오픈소스 개발", "이상윤 교수님 소프트웨어 협업과 배포를 다루는 수업",
     "협업을 위해 어떤 버전 관리 방식을 배우나요", ["분산 버전관리", "분산 버전 관리"],
     "기말고사는 무엇으로 대체하나요", ["팀프로젝트", "팀 프로젝트"]),
]

SOFTWARE = ("소프트웨어전공", "소프트웨어과", "소프트웨어를 전공하는 학생 대상")
CONVERGENCE = ("소프트웨어융합전공", "SW융합전공", "소프트웨어 융합 과정")
NETWORK = ("정보통신공학전공", "정보통신과", "통신공학을 전공하는 학생 대상")
COMPUTER = ("컴퓨터공학전공", "컴공", "컴퓨터공학을 전공하는 학생 대상")
AI = ("인공지능전공", "AI 전공", "인공 지능 전공 과정")
REQUIRED = ("전공필수", "필수 전공 과목", "전공에서 반드시 들어야 하는 과목")
ELECTIVE = ("전공선택", "선택 전공 과목", "전공에서 골라 들을 수 있는 과목")
OPERATORS = {
    "eq": (operator.eq, ("평점이 {}점인", "별 {}개인", "수강생에게 정확히 {}점을 받은")),
    "ge": (operator.ge, ("평점이 {}점 이상인", "{}점은 되는", "수강생 평가 점수가 적어도 {}점인")),
    "gt": (operator.gt, ("평점이 {}점을 초과하는", "{}점을 넘는", "수강생 평가 점수가 {}점보다 높은")),
    "lt": (operator.lt, ("평점이 {}점 미만인", "{}점을 밑도는", "수강생 평가 점수가 {}점보다 낮은")),
}

# The requested scope and matching fact are specified independently of retrieval.
RATING_TASKS = [
    (NETWORK, ELECTIVE, "eq", 5), (NETWORK, ELECTIVE, "ge", 4),
    (NETWORK, ELECTIVE, "lt", 4), (AI, REQUIRED, "ge", 4.5),
    (AI, ELECTIVE, "eq", 4), (SOFTWARE, ELECTIVE, "eq", 5),
    (SOFTWARE, ELECTIVE, "eq", 4.67), (CONVERGENCE, ELECTIVE, "eq", 4.8),
    (CONVERGENCE, ELECTIVE, "eq", 5), (CONVERGENCE, ELECTIVE, "gt", 4.67),
]
CONTENT_TASKS = [
    (COMPUTER, ELECTIVE, LEARNING, "OpenCV", ("OpenCV를 배우는", "오픈CV를 배우는", "OpenCV 영상처리 라이브러리를 쓰는")),
    (COMPUTER, ELECTIVE, LEARNING, "Vuforia", ("Vuforia를 배우는", "뷰포리아를 다루는", "Vuforia AR 제작 도구를 쓰는")),
    (AI, ELECTIVE, LEARNING, "GAN", ("GAN을 배우는", "생성적 적대 신경망을 배우는", "생성 모델로 GAN을 다루는")),
    (AI, REQUIRED, LEARNING, "텐서플로", ("텐서플로를 쓰는", "TensorFlow로 모델을 만드는", "텐서플로 라이브러리로 실습하는")),
    (SOFTWARE, ELECTIVE, LEARNING, "Next.js", ("Next.js를 다루는", "넥스트JS를 배우는", "Next.js 웹 프레임워크를 쓰는")),
    (SOFTWARE, ELECTIVE, LEARNING, "Spring Web MVC", ("Spring Web MVC를 배우는", "스프링 웹 MVC를 다루는", "스프링의 Web MVC를 쓰는")),
    (CONVERGENCE, ELECTIVE, LEARNING, "SQL", ("SQL을 배우는", "관계형 DB 질의에 SQL을 쓰는", "SQL 질의 언어를 다루는")),
    (NETWORK, ELECTIVE, LEARNING, "라즈베리파이", ("라즈베리파이를 다루는", "Raspberry Pi를 쓰는", "라즈베리파이 보드를 실습에 쓰는")),
    (SOFTWARE, ELECTIVE, LEARNING, "HTTP 프로토콜", ("HTTP 프로토콜을 배우는", "웹 통신 HTTP를 다루는", "HTTP 통신을 학습 항목에 넣은")),
    (AI, ELECTIVE, METHOD, "팀프로젝트로 대체", ("기말을 팀프로젝트로 대체하는", "기말 대신 조별 프로젝트를 하는", "기말고사를 팀 과제로 대체하는")),
]

RATING_PAIRS = [(5, 8), (10, 12), (16, 19), (17, 20), (22, 25), (29, 30),
                (34, 37), (41, 49), (5, 30), (12, 37)]
LEARNING_PAIRS = [(2, 4), (10, 12), (16, 49), (17, 19), (20, 22),
                  (23, 25), (29, 34), (30, 41), (37, 52), (8, 52)]


def compact(text):
    return re.sub(r"\s+", "", text).casefold()


def fact(record, field, aliases, *, include_professor=False):
    return {
        "passage": f"{record}:{field}:1",
        "record": record,
        "field": field,
        "aliases": aliases,
        "include_professor": include_professor,
    }


def question_variants(group, kind, queries, facts, *, list_request=False):
    return [
        {"id": f"{group}-{form}", "group": group, "type": kind, "form": form,
         "question": q, "facts": facts, "list_request": list_request,
         "entities": sorted({f["record"] for f in facts}),
         "gold_passages": sorted({f["passage"] for f in facts}),
         "gold_fields": sorted({f["field"] for f in facts})}
        for form, q in zip(FORMS, queries, strict=True)
    ]


def build(rows):
    catalog = dict(rows)
    lookup = {subject[0]: subject for subject in SUBJECTS}

    def names(record):
        _, alias, description, *_ = lookup[record]
        name = catalog[record]["강의명"]
        return (f"{catalog[record]['교수명']} 교수의 {name}", alias, description)

    test = []
    for i, (record, _, _, ql, al, qm, am) in enumerate(SUBJECTS, 1):
        label = names(record)
        rated = catalog[record][RATING] not in ("", "없음", "None")
        if rated and i % 2 == 0:
            score = catalog[record][RATING]
            queries = [f"{label[0]}의 기록된 별점은 얼마인가요?", f"{label[1]} 평점 몇 점이야?",
                       f"{label[2]}, 들은 사람들이 준 점수가 얼마야?"]
            fs = [fact(record, RATING, [score])]
        else:
            queries = [f"{label[0]}의 강의계획서에서 {ql}?", f"{label[1]}, {ql}?",
                       f"{label[2]} 말인데 계획서 기준으로 {ql}? 한 가지만 알려줘."]
            fs = [fact(record, LEARNING, al)]
        test.extend(question_variants(f"T1-{i:02d}", "T1", queries, fs))
        queries = [f"{label[0]} 강의계획서에서 {ql}? 그리고 {qm}?",
                   f"{label[1]} 관련해서 두 가지가 궁금해. {ql}? {qm}?",
                   f"내가 말하는 건 {label[2]}이야. 우선 {ql}? 진행 방식도 궁금해. {qm}?"]
        test.extend(question_variants(f"T2-{i:02d}", "T2", queries,
                                      [fact(record, LEARNING, al), fact(record, METHOD, am)]))

    for i, (dept, category, op, value) in enumerate(RATING_TASKS, 1):
        compare, expressions = OPERATORS[op]
        found = [record for record, row in rows if row["학과명"] == dept[0] and row["이수구분"] == category[0]
                 and row[RATING] not in ("", "없음", "None") and compare(float(row[RATING]), value)]
        assert found, (dept[0], value)
        queries = [f"{dept[j]}의 {category[j]} 중 {expressions[j].format(value)} 강의를 모두 찾아 과목명과 점수를 알려줘."
                   for j in range(3)]
        test.extend(question_variants(f"T3-{i:02d}", "T3", queries,
                                      [fact(r, RATING, [catalog[r][RATING]]) for r in found], list_request=True))
    for i, (dept, category, field, needle, phrases) in enumerate(CONTENT_TASKS, 11):
        found = [record for record, row in rows if row["학과명"] == dept[0] and row["이수구분"] == category[0]
                 and compact(needle) in compact(row[field])]
        assert found, (dept[0], needle)
        where = "학습 주제" if field == LEARNING else "수업 방식"
        queries = [f"{dept[j]}의 {category[j]} 중 강의계획서 {where}에 따라 {phrases[j]} 강의의 이름을 전부 알려줘."
                   for j in range(3)]
        test.extend(question_variants(f"T3-{i:02d}", "T3", queries,
                                      [fact(r, field, [catalog[r]["강의명"]]) for r in found], list_request=True))

    for i, (a, b) in enumerate([*RATING_PAIRS, *LEARNING_PAIRS], 1):
        first, second = names(a), names(b)
        if i <= len(RATING_PAIRS):
            queries = [f"{first[0]}와 {second[0]}의 수록 별점을 비교하고 각각의 점수를 적어줘.",
                       f"{first[1]} vs {second[1]}, 둘 다 평점이 몇 점이야?",
                       f"{first[2]}과 {second[2]} 각각 들은 사람들이 준 점수를 알려줘."]
            fs = [fact(r, RATING, [catalog[r][RATING]]) for r in (a, b)]
        else:
            q1, q2 = lookup[a][3], lookup[b][3]
            queries = [f"두 과목의 학습내용을 구분해 답해줘. {first[j]}에서는 {q1}? {second[j]}에서는 {q2}?"
                       for j in range(3)]
            fs = [fact(a, LEARNING, lookup[a][4]), fact(b, LEARNING, lookup[b][4])]
        test.extend(question_variants(f"T4-{i:02d}", "T4", queries, fs))

    test_records = {r for case in test for r in case["entities"]}
    free_records = sorted(set(catalog) - test_records)
    dev_records, train_records = free_records[::5], [r for i, r in enumerate(free_records) if i % 5]
    docs = {doc.id: doc for doc in source_documents(rows)}

    def auxiliary(records, name):
        result = []
        for r in records:
            course = catalog[r]
            label = f"{course['교수명']} 교수의 {course['강의명']}"
            queries = [
                (LEARNING, "구체적으로 어떤 개념을 학습하나요?"),
                (METHOD, "수업은 주로 어떤 방식으로 진행하나요?"),
                (RATING, "등록된 수강평 별점이 어떻게 되나요? 미기록이면 그렇게 알려줘."),
                ((LEARNING, METHOD), "어떤 내용을 다루고 수업은 어떻게 진행하는지 알려줘."),
                ((METHOD, RATING), "강의 진행 방식하고 수강평에 기록된 별점이 궁금해요."),
            ]
            for i, (fields, question) in enumerate(queries, 1):
                fields = fields if isinstance(fields, tuple) else (fields,)
                if any(f"{r}:{field}:1" not in docs for field in fields):
                    continue
                passage_ids = [f"{r}:{field}:1" for field in fields]
                result.append({"id": f"{name}-{r:02d}-{i}", "question": f"{label} 수업은 {question}",
                               "entities": [r], "gold_fields": list(fields), "gold_passages": passage_ids,
                               "reference": "\n".join(course[field][:350] for field in fields)})
        return result

    assert Counter(x["type"] for x in test) == {"T1": 60, "T2": 60, "T3": 60, "T4": 60}
    assert len({x["question"] for x in test}) == len(test)
    assert set(train_records).isdisjoint(test_records | set(dev_records))
    for item in test:
        for f in item["facts"]:
            body = docs[f["passage"]].page_content
            assert any(compact(alias) in compact(body) for alias in f["aliases"]), (item["id"], f, body)
    source_hash = hashlib.sha256(COURSE_DATA.read_bytes()).hexdigest()
    note = ROOT / NOTE
    return {"version": "lecture-espresso-remeasurement-v1", "source_sha256": source_hash,
            "note_sha256": hashlib.sha256(note.read_bytes()).hexdigest() if note.exists() else None,
            "test_records": sorted(test_records), "dev_records": dev_records, "train_records": train_records,
            "test": sorted(test, key=lambda x: x["id"]), "dev": auxiliary(dev_records, "dev"),
            "train": auxiliary(train_records, "train")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dataset = build(load_course_rows())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dataset, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({s: len(dataset[s]) for s in ("test", "dev", "train", "test_records",
                                                   "dev_records", "train_records")}))


if __name__ == "__main__":
    main()
