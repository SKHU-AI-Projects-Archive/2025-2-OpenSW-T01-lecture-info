"""Run the pinned Qwen model for query analysis and pseudo-passage ranking."""

import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation.espresso_study.retrieval import aggregate, json_file, load_dataset
from utils.course_catalog import COURSE_DATA, load_course_rows
from utils.prompt import analyze_query, apply_chat_template
from utils.source_index import source_documents

FIELD_MAP = {
    "학습내용": "학습내용", "학습주제": "학습내용",
    "수업방식": "수업진행방식", "수업진행방식": "수업진행방식",
    "선수요건": "선수과목과수강요건", "선수과목과수강요건": "선수과목과수강요건",
    "별점": "별점", "평점": "별점", "강의평가": "별점",
}


def load_llm():
    root = COURSE_DATA.parents[1]
    os.environ["HF_HUB_CACHE"] = str(root / "models")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from utils.llm import get_llm

    torch.set_num_threads(4)
    pipe, tokenizer = get_llm("Qwen/Qwen3-4B")
    if pipe is None or pipe.device.type != "cuda" or not pipe.model.is_loaded_in_4bit:
        raise RuntimeError("Pinned Qwen must be loaded in 4-bit mode on CUDA.")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return pipe.model, tokenizer, pipe.device


def generate_prompts(prompts, llm, *, max_new_tokens, batch_size, stage, on_batch=None):
    import torch

    model, tokenizer, device = llm
    full = [apply_chat_template(tokenizer, prompt) for prompt in prompts]
    # Keep padding low without changing the order of returned records.
    lengths = tokenizer(full, return_length=True, verbose=False)["length"]
    ordered = sorted(range(len(full)), key=lengths.__getitem__)
    result = [None] * len(full)
    before = time.perf_counter()
    done = 0

    @torch.inference_mode()
    def run_batch(ids):
        batch = tokenizer([full[i] for i in ids], return_tensors="pt", padding=True).to(device)
        start = time.perf_counter()
        tokens = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
        elapsed = (time.perf_counter() - start) / len(ids)
        sliced = tokens[:, batch.input_ids.shape[1]:]
        return [(text.strip(), round(elapsed, 5)) for text in
                tokenizer.batch_decode(sliced, skip_special_tokens=True)]

    def fit_batch(ids):
        try:
            return run_batch(ids)
        except torch.cuda.OutOfMemoryError:
            if len(ids) == 1:
                raise
        torch.cuda.empty_cache()
        middle = len(ids) // 2
        return fit_batch(ids[:middle]) + fit_batch(ids[middle:])

    offset = 0
    while offset < len(ordered):
        end = min(offset + batch_size, len(ordered))
        # Avoid paging the KV cache to shared GPU memory on long prompts.
        while end > offset + 1 and (end - offset) * (lengths[ordered[end - 1]] + max_new_tokens) > 6400:
            end -= 1
        indices = ordered[offset:end]
        answers = fit_batch(indices)
        for i, score in zip(indices, answers, strict=True):
            result[i] = score
        if on_batch:
            on_batch([(i, result[i]) for i in indices])
        done += len(indices)
        if done == len(ordered) or done // 40 > (done - len(indices)) // 40:
            print(f"{stage}: {done}/{len(ordered)}, {time.perf_counter() - before:.1f}s", flush=True)
        offset = end
    return result


def field_metrics(gold, prediction):
    a, b = set(gold), set(prediction)
    shared = len(a & b)
    p = shared / len(b) if b else 0.0
    r = shared / len(a)
    return {"exact": float(a == b), "precision": p, "recall": r,
            "F1": 2 * p * r / (p + r) if p + r else 0.0}


def parse_analysis(answer, case):
    match = re.search(r"\{.*?\}", answer, re.S)
    try:
        obj = json.loads(match[0]) if match else {}
        k = int(obj["k"])
        fields = obj["필요 정보"]
        if not isinstance(fields, list) or not all(isinstance(a, str) for a in fields):
            raise ValueError()
        normalized = sorted({FIELD_MAP[a.replace(" ", "")] for a in fields if a.replace(" ", "") in FIELD_MAP})
        return max(1, min(15, k)), fields, normalized, True
    except (KeyError, ValueError, TypeError):
        return 10, [], [], False


def analyze(dataset, llm, run, batch_size):
    cases = dataset["test"]
    prompts = [analyze_query(case["question"]) for case in cases]
    answers = generate_prompts(prompts, llm, max_new_tokens=112, batch_size=batch_size, stage="query analyzer")
    rows = []
    for case, (answer, elapsed) in zip(cases, answers, strict=True):
        k, fields, normalized, parsed = parse_analysis(answer, case)
        rows.append({"id": case["id"], "type": case["type"], "form": case["form"], "k": k,
                     "raw_fields": fields, "fields": normalized, "parsed": parsed,
                     "gold_fields": case["gold_fields"], "answer": answer, "seconds_per_batch_item": elapsed,
                     **field_metrics(case["gold_fields"], normalized)})
    save_lines(run / "analyzer.jsonl", rows)
    measures = ("exact", "precision", "recall", "F1")
    groups = {"overall": rows}
    for key in ("type", "form"):
        for name in sorted({r[key] for r in rows}):
            groups[name] = [r for r in rows if r[key] == name]
    result = {key: aggregate([{m: r[m] for m in measures} for r in group])
              for key, group in groups.items()}
    result["parse_failures"] = sum(not r["parsed"] for r in rows)
    json_file(run / "analyzer-metrics.json", result)


def tokenize(text):
    words = re.findall(r"[a-z0-9]+|[가-힣]+", text.casefold())
    return words + [f"#{word[i:i+2]}" for word in words if re.match("[가-힣]", word)
                    for i in range(len(word) - 1)]


class BM25:
    def __init__(self, documents):
        self.lengths = [len(tokenize(x)) for x in documents]
        self.avg = sum(self.lengths) / len(documents)
        self.postings = defaultdict(dict)
        self.count = len(documents)
        for i, document in enumerate(documents):
            for token, freq in Counter(tokenize(document)).items():
                self.postings[token][i] = freq

    def score(self, query):
        scores = np.zeros(self.count, dtype=np.float32)
        for term in set(tokenize(query)):
            entries = self.postings.get(term, {})
            df = len(entries)
            idf = math.log1p((self.count - df + 0.5) / (df + 0.5))
            for i, freq in entries.items():
                scores[i] += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg))
        return scores


def pseudo_order(answer, candidates):
    match = re.search(r"\[[\d,\s]+\]", answer)
    if not match:
        return candidates, False
    try:
        indices = json.loads(match[0])
        if not indices or any(not 1 <= i <= len(candidates) for i in indices):
            return candidates, False
        preferred = [candidates[i - 1] for i in dict.fromkeys(indices)]
    except (TypeError, json.JSONDecodeError):
        return candidates, False
    selected = set(preferred)
    return preferred + [c for c in candidates if c not in selected], True


def labeling(dataset, llm, run, embeddings, batch_size):
    corpus = {doc.id: doc for doc in source_documents(load_course_rows())}
    enc = np.load(embeddings)
    ids = enc["ids"].tolist()
    positions = {key: i for i, key in enumerate(ids)}
    query_positions = {key: i for i, key in enumerate(enc["case_ids"])}
    dense_scores = enc["q0"] @ enc["p"].T
    prepared = []
    for split in ("train", "dev"):
        records = set(dataset[f"{split}_records"])
        pool = [key for key, doc in corpus.items() if doc.metadata["record"] in records]
        dense_pool = [positions[x] for x in pool]
        bm25 = BM25([corpus[key].page_content for key in pool])
        for case in dataset[split]:
            entity = corpus[case["gold_passages"][0]].metadata
            search_text = f"{case['reference']}\n{entity['강의명']} {entity['교수명']}\n{case['question']}"
            order = np.argsort(-bm25.score(search_text), kind="stable")[:10]
            candidates = [pool[i] for i in order]
            similarity = dense_scores[query_positions[case["id"]], dense_pool]
            dense = [pool[i] for i in np.argsort(-similarity, kind="stable")[:10]]
            docs = "\n\n".join(f"[{i}] {corpus[key].page_content[:450]}" for i, key in enumerate(candidates, 1))
            prompt = (
                "아래 질문과 기준 답에 실제 근거를 제공하는 문서를 순서대로 골라라. "
                "특히 강의, 교수, 요청된 정보 항목이 모두 일치해야 한다. "
                "상위 5개 문서 번호를 관련성 높은 순서의 JSON 배열 하나로만 출력하라.\n"
                f"질문: {case['question']}\n기준 답: {case['reference']}\n문서:\n{docs}"
            )
            prepared.append((split, case, candidates, dense, prompt))

    outputs = generate_prompts([r[-1] for r in prepared], llm, max_new_tokens=55,
                               batch_size=batch_size, stage="BM25 → Qwen rerank")
    rows = []
    for (split, case, candidates, dense, _), (response, elapsed) in zip(prepared, outputs, strict=True):
        order, parsed = pseudo_order(response, candidates)
        rows.append({"id": case["id"], "split": split, "gold": case["gold_passages"], "BM25": candidates,
                     "Dense": dense, "BM25+Qwen": order, "parsed": parsed,
                     "raw": response, "seconds_per_batch_item": elapsed})
    save_lines(run / "pseudo-labels.jsonl", rows)
    metric_rows = {}
    for name in ("BM25", "Dense", "BM25+Qwen"):
        metric_rows[name] = []
        for row in rows:
            if row["split"] == "dev":
                gold = set(row["gold"])
                ranking = row[name]
                hit = lambda k: len(gold.intersection(ranking[:k]))
                metric_rows[name].append({"P@1": hit(1), "P@3": hit(3) / 3,
                                          "gold_coverage@3": hit(3) / len(gold),
                                          "gold_coverage@5": hit(5) / len(gold)})
    json_file(run / "pseudo-label-metrics.json", {"validation": {name: aggregate(r) for name, r in metric_rows.items()},
                                                  "parse_failures": sum(not r["parsed"] for r in rows),
                                                  "count": len(rows)})


def save_lines(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    dataset = load_dataset(args.run / "benchmark.json")
    llm = load_llm()
    if not (args.run / "analyzer.jsonl").exists():
        analyze(dataset, llm, args.run, args.batch_size)
    if not (args.run / "pseudo-labels.jsonl").exists():
        labeling(dataset, llm, args.run, args.embeddings, args.batch_size)


if __name__ == "__main__":
    main()
