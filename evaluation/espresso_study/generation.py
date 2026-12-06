"""Measure filtering, depth, merging, answer quality, and groundedness."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation.espresso_study.benchmark import FORMS, RATING, compact
from evaluation.espresso_study.language import generate_prompts, load_llm, read_lines
from evaluation.espresso_study.retrieval import aggregate, by, json_file, load_dataset
from utils.course_catalog import load_course_rows
from utils.source_index import source_documents

MAIN = ("NoRAG", "B0", "E3", "F4")
JUDGED = ("NoRAG", "B0", "E1", "E3", "F3", "F4")
FILTER = ("NoFilter", "B0", "OracleFilter")
DEPTH = ("K3", "K5", "B0", "K15", "DynamicK")
MERGE = ("NoMerge", "B0")


def sample_cases(cases):
    """12 independent intents per T group, with equal expression-form counts."""
    selected = []
    pattern = (0, 2, 4, 5, 7, 9, 11, 12, 14, 15, 17, 19)
    for kind in ("T1", "T2", "T3", "T4"):
        groups = sorted({case["group"] for case in cases if case["type"] == kind})
        for index, offset in enumerate(pattern):
            case_id = f"{groups[offset]}-{FORMS[index % 3]}"
            selected.append(next(x for x in cases if x["id"] == case_id))
    return selected


def make_inputs(cases, rankings, trained, analyses, docs):
    result = []
    ablation = {x["id"] for x in sample_cases(cases)}
    for case in cases:
        key = case["id"]
        named = rankings[key]["rankings"].copy()
        named.update({method: trained[key][method] for method in ("F3", "F4")})
        inferred = analyses[key]
        for method in (*JUDGED, "NoFilter", "OracleFilter", "K3", "K5", "K15", "DynamicK", "NoMerge"):
            ranking = method if method in ("E1", "E3", "F3", "F4") else "B0"
            depth = {"K3": 3, "K5": 5, "K15": 15, "DynamicK": inferred["k"]}.get(method, 10)
            seed = named[ranking][:depth] if method != "NoRAG" else []
            fields = case["gold_fields"] if method == "OracleFilter" else inferred["fields"]
            filtered = [pid for pid in seed if docs[pid].metadata["type"] in fields] if fields else seed
            final = seed if method == "NoFilter" else filtered or seed
            groups = defaultdict(list)
            for pid in final:
                groups[docs[pid].metadata["record"]].append(pid)
            ordered = final if method == "NoMerge" else [pid for group in groups.values() for pid in group]
            context = "\n\n".join(docs[pid].page_content for pid in ordered)
            gold = set(case["gold_passages"])
            result.append({"key": f"{method}/{key}", "id": key, "type": case["type"], "form": case["form"],
                           "method": method, "question": case["question"], "context": context,
                           "retrieved": seed, "input_passages": ordered,
                           "run_generation": method in MAIN or key in ablation,
                           "gold_recall_at_retrieval": len(gold.intersection(seed)) / len(gold),
                           "gold_recall_in_context": len(gold.intersection(ordered)) / len(gold),
                           "context_precision": len(gold.intersection(ordered)) / len(ordered) if ordered else 0,
                           "retrieved_count": len(seed), "context_chunks": len(ordered),
                           "context_entities": len(groups),
                           "context_units": len(ordered) if method == "NoMerge" else len(groups)})
    return result


def answer_prompt(question, context):
    if not context:
        context = "제공된 근거 문서 없음"
    return (
        "당신은 한국어 강의 안내 조교입니다. 질문이 요청한 정보만 간결하게 답하세요. "
        "여러 강의 또는 여러 점수를 묻는다면 각 강의명과 해당 사실을 같은 줄에 명시하세요. "
        "질문에 필요한 정보를 확인할 수 없으면 확인할 수 없다고 답하세요.\n\n"
        f"[근거 문서]\n{context}\n\n[질문]\n{question}\n\n[답변]"
    )


def match_alias(text, alias):
    if re.fullmatch(r"\d+(?:\.\d+)?%?", alias):
        value, percent = alias.rstrip("%"), alias.endswith("%")
        if "." in value and float(value).is_integer():
            value_re = re.escape(value.split(".")[0]) + r"(?:\.0+)?"
        elif "." in value:
            value_re = re.escape(value.rstrip("0")) + "0*"
        else:
            value_re = re.escape(value) + r"(?:\.0+)?"
        suffix = r"\s*(?:%|퍼센트|프로)" if percent else ""
        return re.search(rf"(?<!\d)(?<!\d\.){value_re}(?!\d|\.\d){suffix}", text) is not None
    return compact(alias) in compact(text)


def contained_titles(text, titles):
    compact_text = compact(text)
    found = set()
    for title in sorted(titles, key=lambda x: (-len(compact(x)), x)):
        resolved = compact(title)
        if resolved in compact_text:
            found.add(title)
            compact_text = compact_text.replace(resolved, " ")
    return found


def separate_course_mentions(line, titles):
    """Assign numbers to the course they follow when an answer uses one line."""
    if len(contained_titles(line, titles)) < 2:
        return [line]
    original_offsets = []
    normalized = []
    for i, char in enumerate(line):
        for piece in compact(char):
            original_offsets.append(i)
            normalized.append(piece)
    searchable = "".join(normalized)
    occupied = set()
    starts = []
    for title in sorted(titles, key=lambda x: (-len(compact(x)), x)):
        needle = compact(title)
        for match in re.finditer(re.escape(needle), searchable):
            segment = range(match.start(), match.end())
            if not occupied.intersection(segment):
                occupied.update(segment)
                starts.append(original_offsets[match.start()])
    boundaries = [0, *sorted(starts)[1:], len(line)]
    return [line[a:b].strip() for a, b in zip(boundaries, boundaries[1:])]


def grade_facts(case, answer, catalog):
    expected_records = case["entities"]
    all_titles = set(row["강의명"] for row in catalog.values())
    expected_titles = {catalog[record]["강의명"] for record in expected_records}
    statements = [segment for x in re.split(r"\n+|(?<=[!?。])\s+", answer) if x.strip()
                  for segment in separate_course_mentions(" ".join(x.split()), all_titles)]

    def nearby(name, professor):
        results = []
        for i, statement in enumerate(statements):
            if name not in contained_titles(statement, all_titles):
                continue
            if professor and professor not in statement:
                continue
            # Common output separates course heading and answer by a newline.
            following = statements[i + 1:i + 3]
            tail = []
            for line in following:
                if contained_titles(line, all_titles):
                    break
                tail.append(line)
            results.append(" ".join([statement, *tail]))
        return results

    matches = []
    for item in case["facts"]:
        row = catalog[item["record"]]
        require_association = case["type"] == "T4" or case["list_request"]
        duplicate_title = sum(catalog[r]["강의명"] == row["강의명"] for r in expected_records) > 1
        if require_association:
            if case["type"] == "T3" and item["field"] != RATING:
                match = row["강의명"] in contained_titles(answer, all_titles)
            else:
                candidates = nearby(row["강의명"], row["교수명"] if duplicate_title else None)
                match = any(match_alias(line, alias) for line in candidates for alias in item["aliases"])
        else:
            match = any(match_alias(answer, alias) for alias in item["aliases"])
        matches.append(bool(match))
    extras = contained_titles(answer, all_titles) - expected_titles if case["list_request"] else set()
    return {"matched_facts": sum(matches), "required_facts": len(matches),
            "extra_list_titles": sorted(extras), "complete": all(matches) and not extras}


def context_scores(inputs, tokenizer):
    result = {}
    cached = {}
    for row in inputs:
        context = row["context"]
        if context not in cached:
            cached[context] = len(tokenizer.encode(context, add_special_tokens=False))
        row["context_tokens"] = cached[context]
    metrics = ("gold_recall_at_retrieval", "gold_recall_in_context", "context_precision", "context_chunks",
               "context_tokens", "context_entities", "context_units", "retrieved_count")
    for method in dict.fromkeys(x["method"] for x in inputs):
        result[method] = aggregate([{m: x[m] for m in metrics} for x in inputs if x["method"] == method])
    return result


def resume_prompts(path, stage, prompts, llm, batch_size, max_tokens):
    completed = {}
    if path.exists():
        completed.update({x["prompt"]: (x["text"], x["seconds"]) for x in read_lines(path)})
    remaining = [prompt for prompt in prompts if prompt not in completed]
    with path.open("a", encoding="utf-8") as writer:
        def save(batch):
            for i, (out, sec) in batch:
                prompt = remaining[i]
                writer.write(json.dumps({"prompt": prompt, "text": out, "seconds": sec},
                                        ensure_ascii=False) + "\n")
                completed[prompt] = out, sec
            writer.flush()
        if remaining:
            generate_prompts(remaining, llm, max_new_tokens=max_tokens, batch_size=batch_size,
                             stage=stage, on_batch=save)
    return completed


def copy_answer_scores(rows, field):
    return {key: aggregate([{"question_accuracy": float(a["complete"]),
                             "fact_match_rate": a["matched_facts"] / a["required_facts"],
                             "seconds_per_batch_item": a["seconds_per_batch_item"]}
                            for a in rows if a[field] == key])
            for key in dict.fromkeys(a[field] for a in rows)}


def retrieval_link(rows):
    result = {}
    for method in JUDGED[1:]:
        selected = [row for row in rows if row["method"] == method]
        result[method] = {
            "retrieval_recall_at_10": aggregate(
                [{"recall": r["gold_recall_at_retrieval"]} for r in selected]),
            "all_gold_in_context": copy_answer_scores(
                [r for r in selected if r["gold_recall_in_context"] == 1], "method").get(method, {"count": 0}),
            "some_gold_missing_from_context": copy_answer_scores(
                [r for r in selected if r["gold_recall_in_context"] < 1], "method").get(method, {"count": 0}),
        }
    return result


def judge_prompt(row, case, catalog):
    gold = "\n".join(f"- {catalog[f['record']]['강의명']} ({catalog[f['record']]['교수명']}): {f['aliases'][0]}"
                     for f in case["facts"])
    context = row["context"] or "근거 문서 없음"
    return (
        "질문과 정답 기준을 읽고 평가할 답변을 채점하세요. 정확성, 완전성, 관련성은 각각 정수 1부터 5까지입니다. "
        "충실도는 답변이 실제 입력 근거로 뒷받침되는 정도를 1부터 5까지 매기세요. "
        "근거 문서 없음이면 충실도는 0, unsupported는 null입니다. "
        "근거 문서가 있는 경우 문서가 뒷받침하지 않는 사실 주장이 하나라도 있으면 unsupported는 true입니다. "
        "출력은 JSON 객체 하나만 쓰세요. "
        '{"correctness":1,"completeness":1,"faithfulness":1,"relevance":1,"unsupported":false}\n'
        f"질문: {row['question']}\n정답 기준:\n{gold}\n입력 근거:\n{context}\n평가 대상 답변:\n{row['answer']}"
    )


def judge_parse(text, has_context):
    try:
        match = re.search(r"\{.*?\}", text, re.S)
        obj = json.loads(match[0])
        names = ["correctness", "completeness", "relevance"]
        if has_context:
            names.append("faithfulness")
        result = {k: obj[k] for k in names}
        if any(type(v) is not int or not 1 <= v <= 5 for v in result.values()):
            return None
        if has_context:
            unsupported = obj["unsupported"]
            if type(unsupported) is not bool:
                return None
            result["unsupported"] = float(unsupported)
        return result
    except (TypeError, KeyError, ValueError):
        return None


def save_compact_traces(path, rows):
    with path.open("w", encoding="utf-8") as writer:
        for row in rows:
            compact_row = {k: v for k, v in row.items() if k not in ("context", "run_generation")}
            writer.write(json.dumps(compact_row, ensure_ascii=False) + "\n")


def save_answer_results(run, scored, cases, unique_count):
    sample_ids = {c["id"] for c in sample_cases(cases)}
    main = [row for row in scored if row["method"] in MAIN]
    ablation = [row for row in scored if row["id"] in sample_ids]
    json_file(run / "answer-metrics.json", {
        "all_240": copy_answer_scores(main, "method"),
        "types_240": {kind: copy_answer_scores([r for r in main if r["type"] == kind], "method")
                      for kind in ("T1", "T2", "T3", "T4")},
        "forms_240": {form: copy_answer_scores([r for r in main if r["form"] == form], "method") for form in FORMS},
        "field_filter_48": copy_answer_scores([r for r in ablation if r["method"] in FILTER], "method"),
        "retrieval_depth_48": copy_answer_scores([r for r in ablation if r["method"] in DEPTH], "method"),
        "merge_48": copy_answer_scores([r for r in ablation if r["method"] in MERGE], "method"),
        "retriever_comparison_48": copy_answer_scores([r for r in ablation if r["method"] in JUDGED], "method"),
        "retrieval_answer_link_48": retrieval_link(ablation),
        "unique_generated_prompts": unique_count, "prompt_token_cap": 128, "ablation_questions": sorted(sample_ids),
        "grader": "fact aliases, numeric boundaries, course-associated comparison facts",
    })
    save_compact_traces(run / "answer-traces.jsonl", scored)
    return sample_ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--regrade", action="store_true", help="Apply the scoring rule to saved model responses.")
    args = p.parse_args()
    dataset = load_dataset(args.run / "benchmark.json")
    cases = dataset["test"]
    index = {c["id"]: c for c in cases}
    course_rows = load_course_rows()
    catalog = dict(course_rows)
    if args.regrade:
        rows = read_lines(args.run / "answer-traces.jsonl")
        config = json.loads((args.run / "answer-metrics.json").read_text(encoding="utf-8"))
        changed = 0
        for row in rows:
            grade = grade_facts(index[row["id"]], row["answer"], catalog)
            changed += grade["complete"] != row["complete"]
            row.update(grade)
        save_answer_results(args.run, rows, cases, config["unique_generated_prompts"])
        print(f"Graded {len(rows)} saved answers. Complete-answer status changed for {changed}.")
        return
    if args.cache is None:
        p.error("--cache is required when generating answers")
    docs = {doc.id: doc for doc in source_documents(course_rows)}
    ranks = {x["id"]: x for x in read_lines(args.run / "passage-ranking.jsonl")}
    trained = {x["id"]: x for x in read_lines(args.run / "trained-rankings.jsonl")}
    analyzer = {x["id"]: x for x in read_lines(args.run / "analyzer.jsonl")}
    inputs = make_inputs(cases, ranks, trained, analyzer, docs)
    llm = load_llm()
    json_file(args.run / "context-metrics.json", context_scores(inputs, llm[1]))
    args.cache.mkdir(parents=True, exist_ok=True)

    scored = [x for x in inputs if x["run_generation"]]
    prompts_by_key = {x["key"]: answer_prompt(x["question"], x["context"]) for x in scored}
    unique = list(dict.fromkeys(prompts_by_key.values()))
    answers = resume_prompts(args.cache / "generation-cache.jsonl", "answer generation", unique, llm,
                             args.batch_size, 128)
    for row in scored:
        response, sec = answers[prompts_by_key[row["key"]]]
        row["answer"] = response
        row["seconds_per_batch_item"] = sec
        row.update(grade_facts(index[row["id"]], row["answer"], catalog))

    sample_ids = save_answer_results(args.run, scored, cases, len(unique))
    print("Answer metrics saved", flush=True)

    to_judge = [x for x in scored if x["method"] in JUDGED and x["id"] in sample_ids]
    to_prompt = {row["key"]: judge_prompt(row, index[row["id"]], catalog) for row in to_judge}
    outcomes = resume_prompts(args.cache / "judge-cache.jsonl", "Qwen judge", list(dict.fromkeys(to_prompt.values())),
                              llm, args.batch_size, 80)
    judged = []
    for row in to_judge:
        raw, elapsed = outcomes[to_prompt[row["key"]]]
        judged.append({"id": row["id"], "method": row["method"], "answer": raw,
                       "metrics": judge_parse(raw, bool(row["context"])), "seconds_per_batch_item": elapsed})
    save_compact_traces(args.run / "judge-traces.jsonl", judged)
    json_file(args.run / "judge-metrics.json", {
        m: {"parsed": aggregate([x["metrics"] for x in judged if x["method"] == m and x["metrics"]]),
            "invalid": sum(x["method"] == m and x["metrics"] is None for x in judged)} for m in JUDGED
    })


if __name__ == "__main__":
    main()
