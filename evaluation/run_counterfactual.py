"""Replay the baseline answer generator while varying only the supplied evidence."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from run_baseline import ROOT, write_jsonl


BASELINE = ROOT / "evaluation/runs/baseline-v1"
SOURCE = ROOT / "data/cleaned_data.csv"
FIELDS = ("강의명", "교수명", "학과명", "이수구분", "별점")
GENERATION = {"max_new_tokens": 1024, "do_sample": False}


def evidence(rows, records, scope=None):
    blocks = []
    if scope:
        blocks.append(f"[원본 자료 조회 범위]\n{scope}의 수록 과목 {len(records)}개 전체입니다. "
                      "별점이 없는 과목은 '미수록'으로 표시합니다.")
    for record in records:
        row = rows[record - 1]
        values = [f"{field}: {row[field]}" for field in FIELDS[:-1]]
        rating = row["별점"]
        values.extend(("[강의평가]", f"별점: {'미수록' if rating == '없음' else rating}"))
        blocks.append("\n".join(values))
    return "\n\n".join(blocks)


def make_trials():
    dataset = json.loads((ROOT / "evaluation/baseline-v1.json").read_text(encoding="utf-8"))
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != dataset["source"]["sha256"]:
        raise ValueError("The source CSV no longer matches the evidence records.")
    with SOURCE.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    cases = {case["id"]: case for case in dataset["cases"]}
    traces = {row["id"]: row for row in map(json.loads, (BASELINE / "traces.jsonl").read_text(
        encoding="utf-8").splitlines())}
    trials = []
    for case_id in ("REC-03", "REC-04"):
        case = cases[case_id]
        trace = traces[case_id]
        if case["question"] != trace["question"]:
            raise ValueError(f"The stored trace question differs for {case_id}.")
        trial = {"id": case_id, "question": case["question"]}
        catalog = case["catalog_check"]
        trials.append({**trial, "context_kind": "actual", "context": trace["model_context"],
                       "historical_answer": trace["answer"]})
        if case_id == "REC-03":
            records = catalog["matching_records"][:1]
            trials.append({**trial, "context_kind": "one_match", "records": records,
                           "context": evidence(rows, records)})
        records = catalog["candidate_records"]
        scope = " ".join(catalog["equals"].values())
        trials.append({**trial, "context_kind": "complete_scope", "records": records,
                       "context": evidence(rows, records, scope)})
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--contexts-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    trials = make_trials()
    if args.contexts_only:
        with output.open("x", encoding="utf-8") as file:
            for trial in trials:
                write_jsonl(file, trial)
        return

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    models = ROOT / "models"
    os.environ["HF_HUB_CACHE"] = str(models)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from utils.llm import get_llm
    from utils.prompt import apply_chat_template, build_prompt, extract_answer

    model_id = "Qwen/Qwen3-4B"
    model_key = "models--Qwen--Qwen3-4B"
    manifest = json.loads((BASELINE / "manifest.json").read_text(encoding="utf-8"))
    revision = (models / model_key / "refs/main").read_text(encoding="utf-8").strip()
    if revision != manifest["model_revisions"][model_key]:
        raise ValueError(f"Unexpected {model_id} revision: {revision}")
    pipe, tokenizer = get_llm(model_id)
    if pipe is None or pipe.device.type != "cuda" or not pipe.model.is_loaded_in_4bit:
        raise RuntimeError("The counterfactual requires the baseline 4-bit Qwen on CUDA.")
    runtime = {"model": model_id, "revision": revision, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(pipe.device), "generation": GENERATION}
    with output.open("x", encoding="utf-8") as file:
        for trial in trials:
            prompt = apply_chat_template(tokenizer, build_prompt(trial["question"], trial["context"]))
            generated = pipe(prompt, **GENERATION)[0]["generated_text"]
            write_jsonl(file, {**trial, "answer": extract_answer(generated), "runtime": runtime,
                               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
            print(trial["id"], trial["context_kind"], flush=True)


if __name__ == "__main__":
    main()
