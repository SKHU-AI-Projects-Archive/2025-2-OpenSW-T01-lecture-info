"""Plan source-grounded queries and allocate evidence by course and requested field."""

import json
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from utils.catalog_retrieval import LIMITS, compact, course_mentions
from utils.course_catalog import MISSING_VALUES, load_course_rows
from utils.prompt import apply_chat_template, extract_answer
from utils.source_index import EMBEDDING_CACHE, source_documents, source_sha


DEFAULT_MODEL = EMBEDDING_CACHE / 'lecture-evidence-v1.npz'
FIELDS = {
    'learning': ('학습내용',), 'teaching': ('수업진행방식',), 'requirements': ('선수과목과수강요건',),
    'rating': ('별점',), 'reviews': ('강의평가_높음', '강의평가_낮음'),
}
OPERATORS = {key: getattr(operator, key) for key in ('lt', 'le', 'eq', 'ge', 'gt')}
PROGRAM_WORDS = {
    '소프트웨어융합전공': r'(?:소프트웨어|SW)\s*융합',
    '소프트웨어전공': r'소프트웨어(?:\s*를\s*전공|\s*전공|\s*쪽)',
    '컴퓨터공학전공': r'컴퓨터\s*공학|컴공',
    '정보통신공학전공': r'정보\s*통신|통신\s*공학',
    '인공지능전공': r'인공\s*지능|(?<![a-z])AI(?![a-z])',
    '빅데이터응용전공': r'빅\s*데이터\s*응용',
}
CATEGORY_WORDS = {
    '전공선택': r'전공\s*선택|선택\s*(?:전공|과목|수업|강의|할|해\s*들)|골라\s*들',
    '전공필수': r'전공\s*필수|필수\s*(?:전공|과목|수업|로)|(?:꼭|반드시)\s*들',
    '전공탐색': r'전공\s*탐색',
}
LIST_WORDS = re.compile(r'전부|모두|전체|빠짐없이|빠뜨리지|하나도\s*빼지|다\s*(?:찾|알려)')
OTHER_FILTERS = re.compile(r'배우는|학습하|다루는|실습|시험|과제|프로젝트|후기.{0,12}(?:많|적)|'
                           r'하나만|한\s*개만|제외|빼고|말고|외에|외의|또는|거나|혹은|'
                           r'%|퍼센트|선수|학점|학년|교수|학부|대면|온라인|출석|부담|팀플')
RATE_PHRASES = (
    ('ge', r'이상|보다\s*낮지\s*않'), ('le', r'이하|(?:보다\s*)?넘지\s*않'),
    ('gt', r'초과|보다\s*(?:높|후하)|넘'), ('lt', r'미만|에\s*못\s*(?:미치|미친|닿)|보다\s*낮'),
    ('eq', r'과\s*같|인\b'),
)


def scope_hints(question, vocabulary):
    """Cross-check the model's broad filters against the actual question."""
    programs = []
    rest = question
    for name, pattern in PROGRAM_WORDS.items():
        if name in vocabulary['학과명'] and re.search(pattern, rest, re.I):
            programs.append(name)
            rest = re.sub(pattern, ' ', rest, flags=re.I)
    categories = [name for name, pattern in CATEGORY_WORDS.items()
                  if name in vocabulary['이수구분'] and re.search(pattern, question)]
    return programs, categories


def rating_hints(question):
    values = []
    for match in re.finditer(r'(?<![\d.])\d+(?:\.\d+)?', question):
        value = float(match[0])
        if not 0 <= value <= 5:
            return ()
        tail = re.sub(r'^\s*(?:점\s*)?(?:이(?![상하])|가|을|를)?\s*', '', question[match.end():])
        head = question[:match.start()]
        if re.search(r'(?:적어도|최소)\s*$', head):
            op = 'ge'
        elif re.search(r'(?:정확히|딱)\s*$', head):
            op = 'eq'
        else:
            op = next((key for key, pattern in RATE_PHRASES if re.match(pattern, tail)), None)
        if op is None:
            return ()
        values.append((op, value))
    return tuple(values) if 1 <= len(values) <= 2 else ()


@dataclass(frozen=True)
class QueryPlan:
    mode: str = 'search'
    fields: tuple = ()
    scopes: tuple = ()
    targets: tuple = ()
    ratings: tuple = ()


def plan_prompt(question, vocabulary):
    departments = ', '.join(vocabulary['학과명'])
    categories = ', '.join(vocabulary['이수구분'])
    return (
        '한국어 대학 강의 질문을 분석해 JSON 객체 한 개만 출력하세요. 답변이나 강의명 추측을 하지 마세요.\n'
        '{"mode":"search","fields":[],"department":null,"category":null,"targets":[],"ratings":[]}\n'
        'fields에는 요청된 정보만 넣습니다. learning(배우는 내용·도구·개념), teaching(수업 진행·시험·과제·시간 비중), '
        'requirements(선수 요건), rating(별점·학생들이 준 점수), reviews(의견·후기). 복수 선택 가능.\n'
        '두 강의를 비교하면 mode는 compare, targets에는 질문에 나온 강의별 명칭 또는 묘사를 분리해 그대로 넣습니다. '
        '교수명은 같은 대상의 묘사에 포함하세요. 질문에 없는 표현을 덧붙이지 마세요.\n'
        '조건에 맞는 강의를 나열할 때 mode는 list입니다. '
        '강의 목록 전체를 요청하고 점수의 수치 조건과 학과·이수구분만으로 충족 여부를 판단할 수 있으면 mode는 rating_list, '
        'ratings는 [[비교연산, 점수], ...]입니다. lt 미만, le 이하, eq 동일, ge 이상, gt 초과입니다. '
        '점수 이외에 배우는 내용·실습·과제·개설 시점처럼 추가 조건이 하나라도 있으면 list를 쓰세요. '
        '조건 비교 연산 예시: 3에 못 미침=lt, 4.5보다 낮지 않음=ge, 4.25를 넘지 않음=le, '
        '4점보다 후함=gt, 적어도 4.3=ge.\n'
        '학과나 이수구분으로 목록의 범위를 좁힐 때만 다음 목록에서 정확한 표기를 선택하세요. '
        '명시된 범위가 없으면 null입니다. 필수로 들어야 함=전공필수, 골라 들을 수 있음=전공선택.\n'
        f'학과 목록: {departments}\n이수구분 목록: {categories}\n질문: {question}'
    )


def parse_plan(text, question, vocabulary):
    programs, categories = scope_hints(question, vocabulary)
    scope = [(field, matches[0]) for field, matches in (('학과명', programs), ('이수구분', categories)) if len(matches) == 1]
    whole_list = bool(LIST_WORDS.search(question))
    ratings = rating_hints(question) if whole_list else ()
    unscoped_question = question
    for program in programs:
        unscoped_question = re.sub(PROGRAM_WORDS[program] + r'(?:\s*전공)?', ' ', unscoped_question, flags=re.I)
    filter_text = re.sub(r'(?:빠뜨리지|빼지|누락하지|빠지지)\s*말고', '', question)
    if (ratings and len(programs) == len(categories) == 1 and not OTHER_FILTERS.search(filter_text)
            and not any(re.search(pattern, question) for _, pattern in LIMITS)
            and not course_mentions(compact(unscoped_question), vocabulary.get('강의명', ()))
            and re.search(r'별점|평점|수강평|학생|들은\s*사람|평가|점수', question)):
        return QueryPlan('rating_list', ('별점',), tuple(scope), ratings=ratings)

    match = re.search(r'\{.*\}', text, re.S)
    try:
        obj = json.loads(match[0]) if match else {}
        mode = obj['mode']
        if mode not in ('search', 'compare', 'list', 'rating_list'):
            return QueryPlan()
        raw_fields, raw_targets, raw_ratings = (obj[key] for key in ('fields', 'targets', 'ratings'))
        if not all(isinstance(value, list) for value in (raw_fields, raw_targets, raw_ratings)):
            return QueryPlan()
        fields = tuple(dict.fromkeys(field for key in raw_fields if isinstance(key, str)
                                     for field in FIELDS.get(key.removesuffix('s') if key == 'ratings' else key, ())))
        normalized = compact(question)
        targets = tuple(dict.fromkeys(value.strip() for value in raw_targets[:4]
                                     if isinstance(value, str) and len(compact(value)) >= 2
                                     and compact(value) in normalized))
        for key, field in (('department', '학과명'), ('category', '이수구분')):
            value = obj.get(key)
            if value in vocabulary[field] and all(existing != field for existing, _ in scope):
                scope.append((field, value))
        if mode in ('list', 'rating_list') or (mode == 'search' and whole_list and scope):
            if re.search(r'학습\s*내용|학습하|배우는|계획에\s*포함', question):
                fields = ('학습내용',)
            return QueryPlan('list', fields, tuple(scope))
        return QueryPlan(mode, fields, tuple(scope), targets)
    except (ValueError, TypeError, KeyError):
        return QueryPlan()


def answer_prompt(question, context):
    return (
        '당신은 한국어 강의 안내 조교입니다. 질문이 요청한 정보만 간결하게 답하세요. '
        '여러 강의 또는 여러 점수를 묻는다면 각 강의명과 해당 사실을 같은 줄에 명시하세요. '
        '질문에 필요한 정보를 확인할 수 없으면 확인할 수 없다고 답하세요.\n\n'
        f'[근거 문서]\n{context or "제공된 근거 문서 없음"}\n\n[질문]\n{question}\n\n[답변]'
    )


def project(vectors, down, up):
    updated = vectors + (vectors @ down.T) @ up.T
    return updated / np.maximum(np.linalg.norm(updated, axis=-1, keepdims=True), 1e-12)


class EvidenceSearch:
    def __init__(self, rows, artifact):
        self.rows = dict(rows)
        self.documents = tuple(source_documents(rows))
        self.doc_ids = [doc.id for doc in self.documents]
        self.entities = np.array([doc.metadata['record'] for doc in self.documents])
        self.fields = np.array([doc.metadata['type'] for doc in self.documents])
        self.indices = {key: np.flatnonzero(self.entities == key) for key in self.rows}
        self.vocabulary = {field: sorted({row[field] for row in self.rows.values()})
                           for field in ('학과명', '이수구분', '강의명', '교수명')}
        if artifact['source_sha256'].item() != source_sha() or artifact['ids'].tolist() != self.doc_ids:
            raise ValueError('Research retrieval model and CSV source differ. Rebuild the model artifact.')
        self.passages = artifact['passages']
        self.query_down = artifact['query_down']
        self.query_up = artifact['query_up']
        self.learned = project(self.passages, artifact['passage_down'], artifact['passage_up'])

    def context(self, indices):
        # Each field retains its source passage ID even when grouped in the prompt.
        groups = {}
        for i in indices:
            doc = self.documents[i]
            groups.setdefault(doc.metadata['record'], []).append(doc.page_content)
        return '\n\n'.join('\n\n'.join(group) for group in groups.values())

    def eligible(self, plan):
        return [key for key, row in self.rows.items() if all(row[field] == value for field, value in plan.scopes)]

    def exact_scope(self, plan):
        if plan.mode != 'rating_list':
            return None
        eligible = self.eligible(plan)
        selected = []
        for key in eligible:
            value = self.rows[key]['별점']
            if value not in MISSING_VALUES and all(OPERATORS[op](float(value), limit) for op, limit in plan.ratings):
                selected.append(key)
        passages = [int(i) for key in selected for i in self.indices[key] if self.fields[i] == '별점']
        prefix = '수록 자료에서 조건을 충족하는 강의는 다음과 같습니다.'
        lines = [f"- {self.rows[key]['강의명']} ({self.rows[key]['교수명']} 교수) · {self.rows[key]['별점']}점" for key in selected]
        answer = '\n'.join((prefix, *lines)) if lines else '수록 자료에서 조건을 충족하는 강의는 0개입니다.'
        return self.result(passages, 'verified_rating_list', answer=answer, checked=len(eligible))

    def result(self, indices, route, *, answer=None, checked=None):
        return {'route': route, 'evidence': [self.doc_ids[i] for i in indices], 'context': self.context(indices),
                'answer': answer, 'checked_records': checked}

    def rank(self, embeddings, question, plan):
        vectors = np.asarray(embeddings, dtype=np.float32)
        scores = project(vectors, self.query_down, self.query_up) @ self.learned.T
        return self.allocate(scores, question, plan)

    def course_scores(self, scores, text, eligible):
        match = compact(text)
        for department in course_mentions(match, self.vocabulary['학과명']):
            match = match.replace(compact(department), '')
        titles = course_mentions(match, self.vocabulary['강의명'])
        professors = course_mentions(match, self.vocabulary['교수명'])
        values = []
        for key in eligible:
            row = self.rows[key]
            base = float(scores[self.indices[key]].max())
            bonus = 0.06 * (row['강의명'] in titles) + 0.035 * (row['교수명'] in professors)
            values.append((key, base + bonus))
        return sorted(values, key=lambda item: -item[1])

    def allocate(self, scores, question, plan):
        eligible = self.eligible(plan) if plan.mode in ('list', 'rating_list') else list(self.rows)
        if not eligible:
            return self.result([], 'semantic')
        whole_order = self.course_scores(scores[0], question, eligible)
        # The input question is always scored. Comparison spans add independent candidate votes.
        chosen = []
        for mention, per_target in zip(plan.targets if plan.mode == 'compare' else (), scores[1:], strict=True):
            order = self.course_scores(per_target, mention, eligible)
            key, _ = next(((key, score) for key, score in order if key not in chosen), order[0])
            chosen.append(key)
        if plan.mode == 'list':
            chosen = [key for key, _ in whole_order[:10]]
        elif plan.mode == 'compare':
            chosen.extend(key for key, _ in whole_order if key not in chosen and len(chosen) < 4)
        else:
            best = whole_order[0][1]
            chosen = [key for key, score in whole_order[:3] if best - score <= 0.06]
            if len(chosen) == 1:
                chosen.extend(key for key, _ in whole_order[1:2])

        indices = []
        field_mask = np.isin(self.fields, plan.fields)
        for key in chosen:
            record = self.indices[key]
            max_score = scores[:, record].max(axis=0)
            order = record[np.argsort(-(max_score + 0.10 * field_mask[record]), kind='stable')]
            if plan.mode == 'list' and plan.fields:
                best = next((int(i) for i in order if field_mask[i]), int(order[0]))
                indices.append(best)
                continue
            # Reserve one slot per requested field, up to the per-query evidence budget.
            group = list(dict.fromkeys(int(matches[0]) for field in plan.fields
                                       if len(matches := order[self.fields[order] == field])))
            budget = 2 if plan.mode == 'compare' else 4
            group = group[:budget]
            group.extend(int(i) for i in order if i not in group and len(group) < budget)
            indices.extend(group)
        # Use a bounded budget and retain one passage from each candidate before adding extras.
        if len(indices) > 10:
            first = list({int(self.entities[i]): i for i in reversed(indices)}.values())[::-1]
            indices = (first + [i for i in indices if i not in first])[:10]
        result = self.result(indices, 'semantic_list' if plan.mode == 'list' else 'semantic')
        if plan.mode == 'list' and len(chosen) < len(eligible):
            result['context'] = '아래 자료는 검색된 후보입니다. 전체 목록 또는 결과 0건을 단정하지 마세요.\n\n' + result['context']
        return result


def initialize(path: Path = DEFAULT_MODEL):
    from utils.embedding import get_embedding_model
    from utils.llm import get_llm

    rows = load_course_rows()
    with np.load(path) as artifact:
        search = EvidenceSearch(rows, artifact)
    pipe, tokenizer = get_llm('Qwen/Qwen3-4B')
    if pipe is None:
        raise RuntimeError('Research language model failed to load.')
    encoder = get_embedding_model(cache_folder=str(EMBEDDING_CACHE), device='cpu')
    model_lock = Lock()

    def complete(prompt, limit):
        prompt = apply_chat_template(tokenizer, prompt)
        with model_lock:
            raw = pipe(prompt, max_new_tokens=limit, do_sample=False, return_full_text=False)
        return extract_answer(raw[0]['generated_text'])

    def respond(question):
        direct = search.exact_scope(parse_plan('', question, search.vocabulary))
        if direct is not None:
            return direct['answer']
        analyzed = complete(plan_prompt(question, search.vocabulary), 192)
        plan = parse_plan(analyzed, question, search.vocabulary)
        targets = plan.targets if plan.mode == 'compare' else ()
        evidence = search.rank(encoder.embed_documents([question, *targets]), question, plan)
        return complete(answer_prompt(question, evidence['context']), 160)

    return respond
