"""Run the follow-up pipeline and the controlled candidate comparison."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from holdout import DATASET, jsonl, load_oracle, normalized
from run_baseline import ROOT, write_jsonl


OLD_INDEX = ROOT / "rag_output/vectordb"
HISTORICAL = ROOT / "evaluation/runs/baseline-v1"


def audit_index(store, output, rows):
    from utils.catalog_retrieval import REVIEW_FIELDS

    old_chunks = jsonl(HISTORICAL / "index.jsonl")
    old = {}
    for chunk in old_chunks:
        metadata = chunk["metadata"]
        key = (metadata.get("강의명"), metadata.get("교수명"))
        old.setdefault(key, []).append(chunk["text"])
    new_chunks = store.get(include=["metadatas", "documents"])
    indexed = {}
    for metadata, content in zip(new_chunks["metadatas"], new_chunks["documents"], strict=True):
        indexed[(metadata["record"], metadata["type"], metadata["line"])] = (metadata, content)
    source_pairs = {(row["강의명"], row["교수명"]) for row in rows.values()}
    new_pairs = {(meta["강의명"], meta["교수명"]) for meta, _ in indexed.values()}
    result = {"historical_chunks": len(old_chunks), "new_chunks": len(indexed),
              "historical_course_professor_pairs": len(old),
              "source_course_professor_pairs": len(source_pairs),
              "new_course_professor_pairs": len(new_pairs),
              "historical_extra_pairs": sorted(set(old) - source_pairs),
              "historical_missing_pairs": sorted(source_pairs - set(old)),
              "review_lines": {"source": 0, "historical_exact": 0, "new_exact": 0},
              "database_review_lines": {"source": 0, "historical_exact": 0, "new_exact": 0},
              "field_examples": []}
    for record, row in rows.items():
        key = (row["강의명"], row["교수명"])
        legacy = "\n".join(old.get(key, []))
        groups = [result["review_lines"]]
        if row["강의명"] == "데이터베이스":
            groups.append(result["database_review_lines"])
        if row["강의명"] == "디지털영상처리":
            result["field_examples"].append({"record": record, "course": key[0], "professor": key[1],
                "historical_exact_pair": key in old,
                "new_learning_content_exact": row["학습내용"] in indexed[(record, "학습내용", 1)][1]})
        for field in REVIEW_FIELDS:
            if row[field].strip() in {"", "없음", "None"}:
                continue
            for position, line in enumerate(row[field].splitlines(), 1):
                if not line.strip():
                    continue
                exact = indexed[(record, field, position)][1].split(f"[{field}]\n", 1)[1] == line
                for item in groups:
                    item["source"] += 1
                    item["historical_exact"] += normalized(line) in normalized(legacy)
                    item["new_exact"] += exact
    if new_pairs != source_pairs:
        raise ValueError("The rebuilt index changed the source course/professor pairs.")
    if result["review_lines"]["new_exact"] != result["review_lines"]["source"]:
        raise ValueError("The rebuilt index lost source review lines.")
    (output / "index-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")


def compare_candidates(store, catalog, rows, pipe, tokenizer, output):
    from utils.catalog_retrieval import row_document
    from utils.rag_followup import distinct_courses, generate

    baseline = json.loads((ROOT / "evaluation/baseline-v1.json").read_text(encoding="utf-8"))
    cases = [case for case in baseline["cases"]
             if case["type"] in ("conditional_recommendation", "exhaustive_listing")]
    pair_to_record = {(row["강의명"], row["교수명"]): record for record, row in rows.items()}
    saved = {}
    with (output / "candidate-diagnostics.jsonl").open("x", encoding="utf-8") as file:
        for case in cases:
            query = case["question"]
            ranked = store.similarity_search_with_score(query, k=40)
            top = distinct_courses(ranked[:10], limit=10)
            spread = distinct_courses(ranked, limit=6)
            record_lists = {name: [pair_to_record[key] for key in groups if key in pair_to_record]
                            for name, groups in (("top10_hydrated", top), ("diverse40_hydrated", spread))}
            result = catalog.resolve(query)
            record_lists["catalog_or_diverse"] = (
                result.candidate_records if result and result.context else record_lists["diverse40_hydrated"]
            )
            for variant, candidates in record_lists.items():
                complete = bool(result and result.context and variant == "catalog_or_diverse")
                fields = ("별점", "선수과목과수강요건") if "선수" in query else ("별점",)
                context = "\n\n".join(row_document(rows[record], fields) for record in candidates)
                if complete:
                    context = ("[수록 자료 조회 범위]\n아래는 질문에서 지정한 카탈로그 범위의 "
                               f"조회 대상 전체 {len(candidates)}개입니다.\n\n" + context)
                cache_key = query, context
                if cache_key not in saved:
                    saved[cache_key] = generate(query, context, pipe, tokenizer)
                evidence = []
                for fact in case["required_facts"]:
                    sources = fact["evidence"]
                    if sources == "catalog_check":
                        scope = case.get("catalog_check", {}).get("candidate_records", [])
                        covered = complete and set(scope).issubset(candidates)
                    else:
                        covered = all(source["record"] in candidates for source in sources)
                    if covered:
                        evidence.append(fact["id"])
                write_jsonl(file, {"id": case["id"], "type": case["type"], "variant": variant,
                                   "question": query, "candidate_records": candidates, "complete_scope": complete,
                                   "available_facts": evidence, "required_facts": len(case["required_facts"]),
                                   "model_context": context, "answer": saved[cache_key]})
            print(f"후보 비교 {case['id']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=ROOT / "models/course-index-v2")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0",
                        help="Embedding device. Answer generation always uses CUDA.")
    args = parser.parse_args()
    output, index = args.output.resolve(), args.index.resolve()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    models = ROOT / "models"
    os.environ["HF_HUB_CACHE"] = str(models)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    import torch
    from langchain_community.vectorstores import Chroma
    from utils.catalog_retrieval import CourseCatalog
    from utils.course_catalog import load_course_rows
    from utils.embedding import get_embedding_model
    from utils.llm import get_llm
    from utils.rag_followup import respond
    from utils.source_index import open_source_index

    dataset, rows = load_oracle()
    catalog = CourseCatalog(load_course_rows())
    model_revisions = json.loads((HISTORICAL / "manifest.json").read_text(encoding="utf-8"))["model_revisions"]
    for name, expected in model_revisions.items():
        revision = (models / name / "refs/main").read_text(encoding="utf-8").strip()
        if revision != expected:
            raise ValueError(f"Unexpected model revision for {name}: {revision}")
    pipe, tokenizer = get_llm("Qwen/Qwen3-4B")
    if pipe is None or pipe.device.type != "cuda" or not pipe.model.is_loaded_in_4bit:
        raise RuntimeError("The comparison requires the baseline 4-bit Qwen on CUDA.")
    embedding = get_embedding_model(cache_folder=str(models), device=args.device)
    store = open_source_index(index, embedding)
    output.mkdir(parents=True, exist_ok=False)
    audit_index(store, output, rows)
    packages = ("torch", "transformers", "sentence-transformers", "chromadb", "bitsandbytes", "langchain-community")
    manifest = {
        "dataset": dataset["id"], "cases": len(dataset["cases"]), "python": sys.version.split()[0],
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "gpu": torch.cuda.get_device_name(pipe.device), "llm_4bit": pipe.model.is_loaded_in_4bit,
        "embedding_device": args.device, "model_revisions": model_revisions,
        "holdout_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "source_sha256": dataset["source"]["sha256"],
        "index_source_manifest": json.loads((index / "source-manifest.json").read_text(encoding="utf-8")),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    with (output / "traces.jsonl").open("x", encoding="utf-8") as file:
        for number, case in enumerate(dataset["cases"], 1):
            start = time.perf_counter()
            result = respond(case["question"], pipe, tokenizer, store, catalog)
            elapsed = round(time.perf_counter() - start, 3)
            write_jsonl(file, {"id": case["id"], "question": case["question"],
                               "elapsed_seconds": elapsed, **result})
            print(f"[{number}/{len(dataset['cases'])}] {case['id']} {result['route']} {elapsed:.1f}s", flush=True)
    if args.diagnostics:
        with tempfile.TemporaryDirectory(prefix="candidate-index-", dir=models, ignore_cleanup_errors=True) as tmp:
            copy = Path(tmp) / "vectordb"
            shutil.copytree(OLD_INDEX, copy)
            previous_store = Chroma(collection_name="lecture_info", persist_directory=str(copy),
                                    embedding_function=embedding)
            compare_candidates(previous_store, catalog, rows, pipe, tokenizer, output)


if __name__ == "__main__":
    main()
