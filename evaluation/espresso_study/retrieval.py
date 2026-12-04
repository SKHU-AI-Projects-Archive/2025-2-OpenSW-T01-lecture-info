"""Measure dense passage retrieval and entity-query expansion on one fixed corpus."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils.course_catalog import COURSE_DATA, load_course_rows
from utils.source_index import source_documents

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
TEMPERATURE = 0.05
K_VALUES = (1, 3, 5, 10)


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_dataset(path):
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(COURSE_DATA.read_bytes()).hexdigest() != dataset["source_sha256"]:
        raise ValueError("Benchmark was labeled against a different CSV.")
    return dataset


def rank(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def evaluate(cases, rankings, positions):
    rows = []
    for case, order in zip(cases, rankings, strict=True):
        gold = {positions[x] for x in case["gold_passages"]}
        metrics = {}
        for k in K_VALUES:
            hits = len(gold.intersection(order[:k]))
            metrics[f"H@{k}"] = float(hits > 0)
            metrics[f"R@{k}"] = hits / len(gold)
            metrics[f"P@{k}"] = hits / k
        first_rank = next((i for i, value in enumerate(order, 1) if value in gold), None)
        metrics["MRR"] = 1 / first_rank if first_rank else 0.0
        rows.append(metrics)
    return rows


def aggregate(rows):
    if not rows:
        return {"count": 0}
    return {"count": len(rows), **{
        metric: round(float(np.mean([row[metric] for row in rows])), 6) for metric in rows[0]
    }}


def by(cases, metrics, key):
    groups = defaultdict(list)
    for case, values in zip(cases, metrics, strict=True):
        groups[case[key]].append(values)
    return {name: aggregate(group) for name, group in sorted(groups.items())}


def selected_counts(scores):
    order = rank(scores)[:, :10]
    top_scores = np.take_along_axis(scores, order, axis=1)
    probs = np.exp((top_scores - top_scores[:, :1]) / TEMPERATURE)
    probs /= probs.sum(axis=1, keepdims=True)
    mass = probs.cumsum(axis=1)
    return order, {value: np.minimum((mass < value).sum(axis=1) + 1, mass.shape[1])
                   for value in THRESHOLDS}


def expand(question, entities, rows):
    labels = " / ".join(f"{rows[x]['강의명']} ({rows[x]['교수명']} 교수)" for x in entities)
    return f"{question}\n강의 후보: {labels}"


def entity_profiles(rows):
    return [
        f"강의명: {r['강의명']} / 교수명: {r['교수명']} / 학과: {r['학과명']} / "
        f"이수구분: {r['이수구분']}\n학습 주제: {r['학습내용'][:220]}" for _, r in rows
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    root = COURSE_DATA.parents[1]
    os.environ["HF_HUB_CACHE"] = str(root / "models")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    from utils.embedding import get_embedding_model

    dataset = load_dataset(args.run / "benchmark.json")
    rows = load_course_rows()
    catalog = dict(rows)
    docs = list(source_documents(rows))
    ids = [d.id for d in docs]
    positions = {name: i for i, name in enumerate(ids)}
    record_ids = np.array(list(catalog))
    model = get_embedding_model(cache_folder=str(root / "models"), device=args.device)
    timers = {}

    def encode(key, texts):
        started = time.perf_counter()
        embeddings = []
        for start in range(0, len(texts), 48):
            embeddings.extend(model.embed_documents(texts[start:start + 48]))
        timings = {"texts": len(texts), "seconds": round(time.perf_counter() - started, 4)}
        timers[key] = timings
        print(key, timings, flush=True)
        return np.asarray(embeddings, dtype=np.float32)

    passages = encode("corpus", [d.page_content for d in docs])
    entity_vectors = encode("entity_profiles", entity_profiles(rows))
    all_cases = [case for split in ("train", "dev", "test") for case in dataset[split]]
    queries = [case["question"] for case in all_cases]
    query_vectors = encode("query_only", queries)
    entity_ranking, counts = selected_counts(query_vectors @ entity_vectors.T)
    modes = {
        "E1": np.ones(len(queries), dtype=int),
        "E2": np.full(len(queries), 3),
        **{f"adaptive_{s:.1f}": count for s, count in counts.items()},
    }
    strings = {}
    candidates = {}
    for method, eligible in modes.items():
        candidates[method] = [
            record_ids[entity_ranking[i, :n]].tolist() for i, n in enumerate(eligible)
        ]
        strings[method] = [expand(q, e, catalog) for q, e in zip(queries, candidates[method], strict=True)]
    unique = list(dict.fromkeys(text for values in strings.values() for text in values))
    combined = encode("entity_expanded_queries_unique", unique)
    by_text = dict(zip(unique, combined, strict=True))
    embeddings = {"B0": query_vectors}
    embeddings.update({key: np.vstack([by_text[s] for s in texts]) for key, texts in strings.items()})
    rankings = {key: rank(value @ passages.T) for key, value in embeddings.items()}

    train_n, dev_n = len(dataset["train"]), len(dataset["dev"])
    dev_slice = slice(train_n, train_n + dev_n)
    test_slice = slice(train_n + dev_n, None)
    on_dev = {key: aggregate(evaluate(dataset["dev"], values[dev_slice], positions))
              for key, values in rankings.items()}
    best = max((key for key in modes if key.startswith("adaptive")),
               key=lambda key: (on_dev[key]["R@10"], -float(counts[float(key[-3:])][dev_slice].mean())))
    rankings["E3"] = rankings[best]
    embeddings["E3"] = embeddings[best]
    candidates["E3"] = candidates[best]
    global_top = record_ids[entity_ranking[test_slice, 0]]
    entity_correct = np.array([pred in current["entities"] for pred, current in
                               zip(global_top, dataset["test"], strict=True)])
    summaries = {}
    for key, ranking in rankings.items():
        results = evaluate(dataset["test"], ranking[test_slice], positions)
        summaries[key] = {"overall": aggregate(results), "type": by(dataset["test"], results, "type"),
                          "form": by(dataset["test"], results, "form")}
        if key in candidates:
            summaries[key]["selected_average"] = round(float(np.mean(
                [len(x) for x in candidates[key][test_slice]])), 4)
            summaries[key]["top1_correctness"] = {
                label: aggregate([x for x, v in zip(results, entity_correct, strict=True) if v == condition])
                for label, condition in (("correct", True), ("incorrect", False))
            }
    with (args.run / "passage-ranking.jsonl").open("x", encoding="utf-8") as file:
        for i, case in enumerate(all_cases):
            line = {"id": case["id"], "entity_top10": record_ids[entity_ranking[i]].tolist(),
                    "rankings": {key: [ids[j] for j in values[i, :15]] for key, values in rankings.items()},
                    "selected_entities": {key: value[i] for key, value in candidates.items()}}
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.cache, p=passages, ids=np.array(ids), q0=query_vectors,
                        q_adaptive=embeddings["E3"], case_ids=np.array([x["id"] for x in all_cases]))
    summary = {"methods": summaries, "frozen_dev_threshold": best, "dev": on_dev,
               "top1_any_gold": int(entity_correct.sum()), "top1_test_total": len(entity_correct),
               "embeddings_execution": timers, "embedding_device": args.device,
               "corpus_passages": len(docs), "entities": len(record_ids),
               "entity_softmax_temperature": TEMPERATURE,
               "source_sha256": dataset["source_sha256"], "benchmark_sha256": hashlib.sha256(
                   (args.run / "benchmark.json").read_bytes()).hexdigest()}
    json_file(args.run / "retrieval-metrics.json", summary)
    print({key: summaries[key]["overall"]["R@10"] for key in ("B0", "E1", "E2", "E3")}, flush=True)


if __name__ == "__main__":
    main()
