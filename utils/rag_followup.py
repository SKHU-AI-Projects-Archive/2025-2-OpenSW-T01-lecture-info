"""Ground structured queries in the full catalog and semantic queries in course groups."""

from pathlib import Path

from utils.catalog_retrieval import CourseCatalog
from utils.course_catalog import load_course_rows
from utils.prompt import apply_chat_template, build_prompt, extract_answer


def distinct_courses(ranked, limit=6, documents_per_course=2):
    groups = {}
    for doc, _ in ranked:
        key = (doc.metadata.get("강의명"), doc.metadata.get("교수명"))
        if not all(key):
            continue
        if key not in groups and len(groups) >= limit:
            continue
        group = groups.setdefault(key, [])
        if len(group) < documents_per_course:
            group.append(doc)
    return groups


def generate(question, context, pipe, tokenizer, *, strict=False, max_new_tokens=1024):
    if strict:
        context = (
            "아래 강의별 자료의 강의명·교수명이 질문과 일치할 때만 인용하세요. "
            "후기는 해당 강의의 개별 의견으로 표현하세요. 자료에 근거가 없는 정보는 확인할 수 없다고 "
            "밝히고, 일부만 확인 가능하면 그 부분만 답하세요. 조회 범위 전체가 주어진 경우에만 "
            "모두 확인했다거나 결과가 0개라고 말하세요. 후기에서 본 과거 사례로 현재 강의의 "
            "요일·분반·시간표·개설 학기를 확정하지 마세요.\n\n" + context
        )
    prompt = apply_chat_template(tokenizer, build_prompt(question, context))
    result = pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return extract_answer(result[0]["generated_text"])


def respond(question, pipe, tokenizer, store, catalog: CourseCatalog):
    result = catalog.resolve(question)
    if result is not None:
        answer = result.answer
        route = "catalog"
        if answer is None:
            route = "catalog_generation"
            answer = generate(question, result.context, pipe, tokenizer, strict=True)
            if result.limitation:
                answer = f"{answer}\n\n{result.limitation}"
        return {
            "route": route,
            "candidate_records": result.candidate_records,
            "selected_records": result.selected_records,
            "model_context": result.context if route == "catalog_generation" else "",
            "catalog_evidence": result.context,
            "answer": answer,
        }

    groups = distinct_courses(store.similarity_search_with_score(question, k=40))
    context = "\n\n".join(doc.page_content for group in groups.values() for doc in group)
    prompt_context = "질문에 직접 답하고, 가장 관련 있는 강의와 근거를 간결하게 제시하세요.\n\n" + context
    return {
        "route": "semantic",
        "candidate_courses": list(groups),
        "model_context": context,
        "answer": generate(question, prompt_context, pipe, tokenizer, strict=True, max_new_tokens=256),
    }


def initialize(index_path: Path | None = None):
    from utils.embedding import get_embedding_model
    from utils.llm import get_llm
    from utils.rag import _load_vectordb
    from utils.source_index import EMBEDDING_CACHE, INDEX_PATH, open_source_index

    pipe, tokenizer = get_llm("Qwen/Qwen3-4B")
    if pipe is None:
        raise RuntimeError("The follow-up language model failed to load.")
    embedding = get_embedding_model(cache_folder=str(EMBEDDING_CACHE), device="cpu")
    if index_path is not None or INDEX_PATH.exists():
        target = index_path or INDEX_PATH
        store = open_source_index(target, embedding)
    else:
        store = _load_vectordb(embedding)
    catalog = CourseCatalog(load_course_rows())

    def answer(query):
        return respond(query, pipe, tokenizer, store, catalog)["answer"]

    return answer
