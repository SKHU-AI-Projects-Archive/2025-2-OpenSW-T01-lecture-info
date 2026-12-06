"""Time warmed single-input stages on the same eight held-out questions."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from evaluation.espresso_study.generation import MAIN, answer_prompt, make_inputs, sample_cases
from evaluation.espresso_study.language import generate_prompts, load_llm, read_lines
from evaluation.espresso_study.retrieval import (
    entity_profiles, expand, json_file, load_dataset, rank, selected_counts,
)
from utils.course_catalog import COURSE_DATA, load_course_rows
from utils.prompt import analyze_query
from utils.source_index import source_documents


def retrieval_timing(run, cache, cases):
    root = COURSE_DATA.parents[1]
    os.environ["HF_HUB_CACHE"] = str(root / "models")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from evaluation.espresso_study.training import Adapter
    from utils.embedding import get_embedding_model

    torch.set_num_threads(4)
    rows = load_course_rows()
    ids = np.array([key for key, _ in rows])
    model = get_embedding_model(cache_folder=str(root / "models"), device="cuda:0")
    profiles = np.asarray(model.embed_documents(entity_profiles(rows)), dtype=np.float32)
    with np.load(cache / "embeddings.npz") as enc:
        passages = enc["p"]
    query_adapter, passage_adapter = Adapter(passages.shape[1]), Adapter(passages.shape[1])
    weights = torch.load(cache / "checkpoints" / "F4.pt", map_location="cpu", weights_only=True)
    query_adapter.load_state_dict(weights["query"])
    passage_adapter.load_state_dict(weights["passage"])
    with torch.inference_mode():
        projected = passage_adapter(torch.from_numpy(passages)).numpy()
    metrics = json.loads((run / "retrieval-metrics.json").read_text(encoding="utf-8"))
    threshold = float(metrics["frozen_dev_threshold"].split("_")[-1])

    def embed(question):
        return np.asarray(model.embed_documents([question]), dtype=np.float32)

    embed(cases[0]["question"])
    timings = []
    for case in cases:
        question = case["question"]
        start = time.perf_counter()
        query = embed(question)
        embedded = time.perf_counter()
        rank(query @ passages.T)[:, :10]
        base_rank_time = time.perf_counter() - embedded
        start_entity = time.perf_counter()
        order, counts = selected_counts(query @ profiles.T)
        selected = ids[order[0, :counts[threshold][0]]].tolist()
        expanded = expand(question, selected, dict(rows))
        entity_done = time.perf_counter()
        augmented = embed(expanded)
        expanded_done = time.perf_counter()
        rank(augmented @ passages.T)[:, :10]
        expanded_rank_time = time.perf_counter() - expanded_done
        learned_start = time.perf_counter()
        with torch.inference_mode():
            learned = query_adapter(torch.from_numpy(augmented)).numpy()
        rank(learned @ projected.T)[:, :10]
        learned_rank_time = time.perf_counter() - learned_start
        timings.append({"id": case["id"], "query_embedding": embedded - start,
                        "entity_search": entity_done - start_entity, "expanded_embedding": expanded_done - entity_done,
                        "B0_passage_rank": base_rank_time, "E3_passage_rank": expanded_rank_time,
                        "F4_passage_rank": learned_rank_time})
    json_file(run / "latency-retrieval.json", timings)


def language_timing(run, cases):
    retrieval = {r["id"]: r for r in json.loads((run / "latency-retrieval.json").read_text(encoding="utf-8"))}
    docs = {doc.id: doc for doc in source_documents(load_course_rows())}
    ranks = {x["id"]: x for x in read_lines(run / "passage-ranking.jsonl")}
    learned = {x["id"]: x for x in read_lines(run / "trained-rankings.jsonl")}
    analyzer = {x["id"]: x for x in read_lines(run / "analyzer.jsonl")}
    dataset = load_dataset(run / "benchmark.json")
    selected = {case["id"] for case in cases}
    inputs = [x for x in make_inputs(dataset["test"], ranks, learned, analyzer, docs)
              if x["id"] in selected and x["method"] in MAIN]
    llm = load_llm()
    analyze = [analyze_query(case["question"]) for case in cases]
    generates = [answer_prompt(x["question"], x["context"]) for x in inputs]
    generate_prompts([generates[-1]], llm, max_new_tokens=128, batch_size=1, stage="latency warmup")
    measured_analyze = generate_prompts(analyze, llm, max_new_tokens=112, batch_size=1, stage="latency analyzer")
    measured_generate = generate_prompts(generates, llm, max_new_tokens=128, batch_size=1, stage="latency answer")
    analyzer_times = {case["id"]: result[1] for case, result in zip(cases, measured_analyze, strict=True)}
    observations = []
    for item, (_, generation_time) in zip(inputs, measured_generate, strict=True):
        method, key = item["method"], item["id"]
        r = retrieval[key]
        row = {"id": key, "method": method,
               "query_analyzer": analyzer_times[key] if method != "NoRAG" else 0.0,
               "query_embedding": r["query_embedding"] if method != "NoRAG" else 0.0,
               "entity_search": r["entity_search"] if method in ("E3", "F4") else 0.0,
               "expanded_embedding": r["expanded_embedding"] if method in ("E3", "F4") else 0.0,
               "passage_rank": r[f"{method}_passage_rank"] if method != "NoRAG" else 0.0,
               "generation": generation_time}
        row["measured_stage_sum"] = sum(value for value in row.values() if isinstance(value, float))
        observations.append(row)
    summary = {"unit": "seconds", "count_per_method": len(cases), "observations": observations,
               "median": {method: {key: float(np.median([r[key] for r in observations if r["method"] == method]))
                                   for key in observations[0] if key not in ("id", "method")} for method in MAIN}}
    json_file(run / "latency-metrics.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--stage", required=True, choices=("retrieval", "language"))
    args = p.parse_args()
    sample = sample_cases(load_dataset(args.run / "benchmark.json")["test"])
    cases = [sample[12 * group + offset] for group in range(4) for offset in (group % 3, 6 + (group + 1) % 3)]
    if args.stage == "retrieval":
        retrieval_timing(args.run, args.cache, cases)
    else:
        language_timing(args.run, cases)


if __name__ == "__main__":
    main()
