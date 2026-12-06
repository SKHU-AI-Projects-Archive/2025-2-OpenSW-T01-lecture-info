"""Audit the paired benchmark, error categories, and pre-encoded top-K timing."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation.espresso_study.benchmark import compact
from evaluation.espresso_study.language import read_lines
from evaluation.espresso_study.retrieval import json_file, load_dataset
from utils.course_catalog import load_course_rows
from utils.source_index import source_documents


def classify(order, case, docs):
    gold = set(case["gold_passages"])
    hits = len(gold.intersection(order))
    if hits == len(gold):
        return "all_gold"
    if hits:
        return "partial_multi_passage"
    examples = [docs[key].metadata for key in order]
    targets = [docs[key].metadata for key in gold]
    if any(sample["record"] == target["record"] for sample in examples for target in targets):
        return "right_course_wrong_field"
    if any(sample["강의명"] == target["강의명"] for sample in examples for target in targets):
        return "right_title_wrong_professor"
    return "gold_course_absent"


def paired(cases, rankings, variant):
    groups = defaultdict(list)
    indices = {q["id"]: i for i, q in enumerate(cases)}
    pair_data = []
    for case, variants in zip(cases, rankings, strict=True):
        gold = set(case["gold_passages"])
        base = len(gold.intersection(variants["B0"][:10])) / len(gold)
        new = len(gold.intersection(variants[variant][:10])) / len(gold)
        groups[case["group"]].append(new - base)
        pair_data.append((case["form"], base, new))
    means = np.array([np.mean(values) for values in groups.values()])
    assert all(len(values) == 3 for values in groups.values()) and len(indices) == len(cases)
    rng = np.random.default_rng(991)
    draws = means[rng.integers(0, len(means), (4000, len(means)))].mean(axis=1)
    p = {}
    for form in ("official", "alias", "description"):
        rs = [(base, new) for label, base, new in pair_data if label == form]
        p[form] = {"improved": sum(new > base for base, new in rs),
                   "unchanged": sum(new == base for base, new in rs),
                   "regressed": sum(new < base for base, new in rs)}
    return {"R@10_mean_delta": float(means.mean()),
            "cluster_bootstrap_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "paired_groups": len(means), "test_phrase_transitions": p}


def depth_latency(cache, cases, analysis):
    query_ids = {name: i for i, name in enumerate(cache["case_ids"])}
    q = cache["q0"][[query_ids[c["id"]] for c in cases]]
    scores = q @ cache["p"].T
    preset = {"K3": [3] * len(q), "K5": [5] * len(q),
              "K10": [10] * len(q), "K15": [15] * len(q),
              "DynamicK": [analysis[c["id"]]["k"] for c in cases]}
    times = {}
    for name, counts in preset.items():
        samples = []
        for _ in range(6):
            start = time.perf_counter()
            for row, k in zip(scores, counts, strict=True):
                subset = np.argpartition(-row, k - 1)[:k]
                subset[np.argsort(-row[subset], kind="stable")]
            samples.append((time.perf_counter() - start) * 1000 / len(cases))
        times[name] = {"mean_k": float(np.mean(counts)), "median_ms_per_query_rank_only": float(np.median(samples))}
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--embeddings", required=True, type=Path)
    args = p.parse_args()
    d = load_dataset(args.run / "benchmark.json")
    source = load_course_rows()
    rows = dict(source)
    docs = {x.id: x for x in source_documents(source)}
    test = d["test"]
    base = {r["id"]: r["rankings"] for r in read_lines(args.run / "passage-ranking.jsonl")}
    learned = {r["id"]: r for r in read_lines(args.run / "trained-rankings.jsonl")}
    preds = {r["id"]: r for r in read_lines(args.run / "analyzer.jsonl")}
    rank_by_test = [{**base[c["id"]], **{m: learned[c["id"]][m] for m in ("F1", "F4")}} for c in test]
    metrics = {method: Counter() for method in ("B0", "E1", "E3", "F1", "F4")}
    raw = []
    for row, ranks in zip(test, rank_by_test, strict=True):
        case = {"id": row["id"], "type": row["type"], "form": row["form"], "errors": {}}
        for name in metrics:
            label = classify(ranks[name][:10], row, docs)
            metrics[name][label] += 1
            case["errors"][name] = label
        raw.append(case)
    audit = {}
    no_title_rows = []
    title_rows = []
    for case, current in zip(test, rank_by_test, strict=True):
        text = compact(case["question"])
        has_title = any(compact(rows[r]["강의명"]) in text for r in case["entities"])
        gold = set(case["gold_passages"])
        values = {method: len(gold.intersection(current[method][:10])) / len(gold) for method in metrics}
        (title_rows if has_title else no_title_rows).append(values)
    for form in ("official", "alias", "description"):
        choices = [x for x in test if x["form"] == form]
        exact_titles = [
            any(compact(rows[r]["강의명"]) in compact(x["question"]) for r in x["entities"]) for x in choices
        ]
        exact_professors = [any(compact(rows[r]["교수명"]) in compact(x["question"]) for r in x["entities"])
                            for x in choices]
        audit[form] = {"questions": len(choices), "has_gold_title_substring": sum(exact_titles),
                       "has_gold_professor_substring": sum(exact_professors)}
    path = args.run / "retrieval-errors.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for row in raw:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    json_file(args.run / "audit-metrics.json", {"test_surface_forms": audit,
                                                  "literal_title_subgroups": {
                                                      key: {"count": len(group), **{
                                                          m: float(np.mean([row[m] for row in group])) for m in metrics}}
                                                      for key, group in (("present", title_rows), ("absent", no_title_rows))
                                                  },
                                                  "errors": metrics,
                                                  "paired_intervals_R@10": {k: paired(test, rank_by_test, k)
                                                                              for k in ("E1", "E3", "F1", "F4")},
                                                  "topk_cpu_benchmark": depth_latency(np.load(args.embeddings),
                                                                                     test, preds)})


if __name__ == "__main__":
    main()
