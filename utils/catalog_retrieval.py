"""Use the source catalog for exact identities and verifiable numeric filters."""

import operator
import re
from dataclasses import dataclass

from utils.course_catalog import MISSING_VALUES


IDENTITY_FIELDS = ("강의명", "교수명", "학과명", "학부명", "이수구분")
REVIEW_FIELDS = ("강의평가_낮음", "강의평가_높음")
DETAIL_FIELDS = ("학습내용", "수업진행방식", "선수과목과수강요건")
LIMITS = (
    ("요일", r"요일|월[·/,\s]*수[·/,\s]*금|화[·/,\s]*목"),
    ("시간표", r"시간표|교시|시\s*수업|시작\s*시각|수업\s*시간"),
    ("분반", r"분반|몇\s*반"),
    ("개설 학기", r"\d{4}\s*(?:학년도|년)|[12]\s*학기|이번\s*학기|다음\s*학기|개설\s*학기"),
    ("강의실", r"강의실|몇\s*호"),
)
RATING_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*점?\s*(?:을|를|이(?![상하])|가)?\s*(이상|이하|초과|미만|짜리|인|과\s*같은|과\s*동일)?"
)
RATING_OPERATORS = {
    "이상": operator.ge, "이하": operator.le, "초과": operator.gt, "미만": operator.lt,
    "짜리": operator.eq, "인": operator.eq, "과 같은": operator.eq, "과 동일": operator.eq,
}


@dataclass
class CatalogResult:
    candidate_records: list[int]
    selected_records: list[int]
    context: str
    answer: str | None = None
    limitation: str = ""


def compact(text):
    return re.sub(r"\s+", "", text).casefold()


def course_mentions(question, values):
    matches = []
    for value in sorted(values, key=len, reverse=True):
        for match in re.finditer(re.escape(compact(value)), question):
            start, end = match.span()
            if not any(left <= start and end <= right for left, right, _ in matches):
                matches.append((start, end, value))
    return {value for _, _, value in matches}


def row_document(row, fields):
    header = "\n".join(f"{field}: {row[field]}" for field in IDENTITY_FIELDS)
    body = []
    for field in dict.fromkeys(fields):
        value = row[field]
        if field == "별점" or field in REVIEW_FIELDS:
            value = "자료에 미수록" if value in MISSING_VALUES else value
        body.append(f"[{field}]\n{value}")
    return "\n".join((header, *body))


def find_rating_filter(query):
    match = re.search(r"(?:별점|평점)(?:(?!\d).){0,18}", query)
    if not match:
        return None
    rating = RATING_PATTERN.match(query, match.end())
    if not rating:
        return None
    value = float(rating[1])
    comparator = re.sub(r"\s+", " ", rating[2] or "")
    if not 0 <= value <= 5:
        return None
    if not comparator and "점" not in rating[0]:
        return None
    return value, comparator, RATING_OPERATORS.get(comparator, operator.eq)


def review_requested(query):
    return re.search(r"후기|리뷰|강의평|수강평|수강생.{0,8}(?:평가|의견|느낀|좋|아쉽)", query)


class CourseCatalog:
    def __init__(self, rows):
        self.rows = rows
        self.values = {field: {row[field] for _, row in rows if row[field] not in MISSING_VALUES}
                       for field in IDENTITY_FIELDS}

    def resolve(self, query):
        if re.search(r"말고|제외\s*하고|빼고|이외|(?:이상|초과).{0,12}\d+(?:\.\d+)?\s*점?\s*(?:이하|미만)", query):
            if not re.search(r"중복.{0,10}(?:제외|빼고)", query):
                return None
        normalized = compact(query)
        matches = {
            field: course_mentions(normalized, self.values[field]) for field in IDENTITY_FIELDS
        }
        # A short title such as 인공지능 also occurs within the department name.
        without_departments = normalized
        for value in matches["학과명"] | matches["학부명"]:
            without_departments = without_departments.replace(compact(value), "")
        matches["강의명"] = course_mentions(without_departments, self.values["강의명"])

        limits = [label for label, pattern in LIMITS if re.search(pattern, query)]
        has_review = review_requested(query)
        wants_rating = re.search(r"별점|평점|몇\s*점", query)
        wants_professor = re.search(r"누가|누구|어느\s*교수|담당|교수진|맡|가르치|강사|교수.{0,5}(?:성함|이름)", query)
        wants_list = re.search(r"전부|모두|전체|빠짐없이|목록|리스트|어떤|뭐|있는지|몇\s*(?:개|건)|골라|추천|나열|과목과|강의와|다\s*알려", query)
        wants_department = re.search(r"전공도|전공까지|해당\s*전공|어느\s*전공|학과도|학과명", query)
        one = re.search(r"(?<![가-힣])(?:하나|한\s*(?:개|과목|강의|건))", query)
        one = one and not re.search(r"전부|모두|전체|빠짐없이|하나씩", query)
        rating_filter = find_rating_filter(query)
        detail = [
            field for field, pattern in zip(
                DETAIL_FIELDS, (r"학습\s*내용|무엇을 배우", r"수업\s*(?:진행|방식)", r"선수\s*(?:과목|요건)"),
                strict=True,
            ) if re.search(pattern, query)
        ]
        # Leave open-ended constraints to retrieval. A numeric rating and a
        # catalog label alone cannot establish a workload or prerequisite.
        unmodeled = normalized
        for title in matches["강의명"]:
            unmodeled = unmodeled.replace(compact(title), "")
        semantic_filter = re.search(
            r"과제|시험|퀴즈|쪽지|발표|팀플|프로젝트|실습|선수|사용하|배우",
            unmodeled,
        )
        named_course = bool(matches["강의명"])
        if semantic_filter and not (named_course and (has_review or detail)):
            return None

        if not any(matches.values()) and not rating_filter:
            return None
        if not (named_course or wants_list or rating_filter or limits):
            return None

        candidates = [
            (record, row) for record, row in self.rows
            if all(not selected or row[field] in selected for field, selected in matches.items())
        ]
        selected = candidates
        if rating_filter:
            value, _, compare = rating_filter
            selected = [
                (record, row) for record, row in candidates
                if row["별점"] not in MISSING_VALUES and compare(float(row["별점"]), value)
            ]
        if one and selected and rating_filter:
            selected = sorted(selected, key=lambda item: -float(item[1]["별점"]))[:1]

        candidate_records = [record for record, _ in candidates]
        selected_records = [record for record, _ in selected]
        limitation = (
            f"수록 자료에서는 {'·'.join(limits)} 정보를 확인할 수 없어요." if limits else ""
        )
        # A term qualifier on the request changes the population being asked
        # about. The undated catalog cannot establish that population.
        if "개설 학기" in limits and re.search(r"(?:학기|학년도|년)(?:에|의|부터|부터의)", query):
            return CatalogResult(candidate_records, [], "", limitation)

        supported_request = bool(
            rating_filter or has_review or wants_rating or detail
            or (named_course and (wants_professor or wants_department))
            or (wants_list and not named_course)
        )
        if limits and not supported_request:
            return CatalogResult(candidate_records, [], "", limitation)
        if not supported_request:
            return None

        if not selected and named_course:
            return CatalogResult(candidate_records, [], "", "수록 자료에서 해당 강의·교수 조합을 확인할 수 없어요.")

        if (named_course and (has_review or detail)) or (one and rating_filter and re.search(r"이유|왜|근거", query)):
            fields = [*detail, "별점", *REVIEW_FIELDS]
            if not named_course:
                fields += list(DETAIL_FIELDS)
            if named_course and has_review:
                requested_reviews = REVIEW_FIELDS
                positive = re.search(r"좋았|좋은|좋게|장점|긍정|높은.{0,12}(?:후기|리뷰)", query)
                negative = re.search(r"아쉽|아쉬|단점|부정|낮은.{0,12}(?:후기|리뷰)", query)
                if positive and not negative:
                    requested_reviews = ("강의평가_높음",)
                elif negative and not positive:
                    requested_reviews = ("강의평가_낮음",)
                if not detail and all(row[field] in MISSING_VALUES for _, row in selected
                                      for field in requested_reviews):
                    ratings = self.format_rows(selected, wants_rating, False) if wants_rating else ""
                    answer = "해당 강의의 요청하신 후기 본문은 수록 자료에서 확인할 수 없어요."
                    return CatalogResult(candidate_records, selected_records, "",
                                         "\n\n".join(filter(None, (ratings, answer, limitation))))
                fields = [*detail, "별점", *requested_reviews]
            context = "\n\n".join(row_document(row, fields) for _, row in selected)
            return CatalogResult(candidate_records, selected_records, context, limitation=limitation)

        names_only = bool(re.search(r"이름만|성함만", query))
        professor_names_only = named_course and wants_professor and names_only
        count_titles = bool(re.search(r"과목명만|강의명만|과목명\s*기준|강의명\s*기준|중복.{0,10}(?:빼|제외|한 번)", query))
        count_titles |= names_only and not professor_names_only
        if professor_names_only and selected:
            names = dict.fromkeys(row["교수명"] for _, row in selected)
            answer = "\n".join(f"- {name} 교수" for name in names)
        else:
            answer = self.format_rows(selected, bool(wants_rating or rating_filter), count_titles,
                                      show_department=bool(wants_department))
        if not selected:
            answer = "수록 자료에서 조건에 맞는 강의는 0개예요."
            if rating_filter:
                answer = "수록 자료에서 기록된 별점으로 조건을 충족하는 강의는 0개예요."
        elif limits:
            answer = answer.replace("수록 자료 기준", "수록 자료에서 확인 가능한 조건으로 조회한 후보는", 1)
        context = "\n\n".join(row_document(row, ("별점",) if rating_filter or wants_rating else ())
                              for _, row in candidates)
        return CatalogResult(candidate_records, selected_records, context,
                             "\n\n".join(filter(None, (answer, limitation))))

    @staticmethod
    def format_rows(rows, show_rating, count_titles, *, show_department=False):
        keys = set()
        lines = []
        for _, row in rows:
            name, professor = row["강의명"], row["교수명"]
            key = name if count_titles else (name, professor)
            if key in keys:
                continue
            keys.add(key)
            label = name if count_titles else f"{name} ({professor} 교수)"
            if show_rating:
                value = row["별점"]
                label += " · 별점 미수록" if value in MISSING_VALUES else f" · {float(value)}점"
            if show_department:
                label += f" · {row['학과명']}"
            lines.append(f"- {label}")
        return f"수록 자료 기준 {len(keys)}개예요.\n\n" + "\n".join(lines)
