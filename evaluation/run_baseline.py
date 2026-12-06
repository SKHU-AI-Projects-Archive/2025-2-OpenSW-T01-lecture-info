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
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(file, row):
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()


def document_data(document):
    return {"metadata": document.metadata, "text": document.page_content}


def run_cases(cases, output, index_path, models):
    import torch

    from utils import chatbot, rag

    rag.VECTORDB_DIR = str(index_path)
    chatbot.init_chatbot()
    if chatbot.s_pipe is None or chatbot.s_pipe.device.type != "cuda":
        raise RuntimeError("The baseline language model did not load on CUDA.")

    collection = chatbot.vectordb._collection.get(include=["documents", "metadatas"])
    with (output / "index.jsonl").open("w", encoding="utf-8") as file:
        for chunk_id, metadata, text in zip(
            collection["ids"], collection["metadatas"], collection["documents"], strict=True
        ):
            write_jsonl(file, {"id": chunk_id, "metadata": metadata, "text": text})

    manifest_file = output / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest.update({
        "gpu": torch.cuda.get_device_name(chatbot.s_pipe.device),
        "index_chunks": len(collection["ids"]),
        "llm_4bit": chatbot.s_pipe.model.is_loaded_in_4bit,
        "model_revisions": {
            name: (models / name / "refs/main").read_text(encoding="utf-8").strip()
            for name in ("models--Qwen--Qwen3-4B", "models--Snowflake--snowflake-arctic-embed-l-v2.0")
        },
    })
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pipeline = chatbot.s_pipe
    analyze = rag.run_query_analyzer
    search = chatbot.vectordb.similarity_search_with_score
    filter_documents = rag.filter_by_fields
    build = chatbot.build_prompt
    failed = 0

    with (output / "traces.jsonl").open("w", encoding="utf-8") as file:
        for index, case in enumerate(cases, 1):
            trace = {"id": case["id"], "question": case["question"], "generations": []}

            def capture_analysis(*args, **kwargs):
                result = analyze(*args, **kwargs)
                trace["query_analysis"] = result
                return result

            def capture_search(*args, **kwargs):
                result = search(*args, **kwargs)
                trace["search_results"] = [
                    {"rank": rank, "distance": float(score), **document_data(doc)}
                    for rank, (doc, score) in enumerate(result, 1)
                ]
                return result

            def capture_filter(*args, **kwargs):
                result = filter_documents(*args, **kwargs)
                trace["filtered_documents"] = [document_data(doc) for doc in result]
                return result

            def capture_context(question, context):
                trace["model_context"] = context
                return build(question, context)

            def capture_generation(prompt, **kwargs):
                result = pipeline(prompt, **kwargs)
                output_text = result[0]["generated_text"]
                trace["generations"].append({
                    "settings": kwargs,
                    "text": output_text.removeprefix(prompt),
                })
                return result

            start = time.perf_counter()
            try:
                with (
                    patch.object(chatbot, "s_pipe", capture_generation),
                    patch.object(rag, "run_query_analyzer", capture_analysis),
                    patch.object(chatbot.vectordb, "similarity_search_with_score", capture_search),
                    patch.object(rag, "filter_by_fields", capture_filter),
                    patch.object(chatbot, "build_prompt", capture_context),
                ):
                    trace["answer"] = chatbot.chatbot(case["question"])
            except Exception as error:
                trace["error"] = f"{type(error).__name__}: {error}"
                failed += 1
            trace["elapsed_seconds"] = round(time.perf_counter() - start, 3)
            write_jsonl(file, trace)
            print(f"[{index}/{len(cases)}] {case['id']} {trace['elapsed_seconds']:.1f}s", flush=True)

    if failed:
        raise RuntimeError(f"{failed} query executions failed. See traces.jsonl.")


def main():
    parser = argparse.ArgumentParser(description="Run the current chatbot and capture its evidence trace.")
    parser.add_argument("--output", required=True, type=Path, help="A new directory to store this run.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation/baseline-v1.json")
    args = parser.parse_args()
    output = args.output.resolve()
    dataset_path = args.dataset.resolve()
    os.chdir(ROOT)
    models = (ROOT / "models").resolve(strict=True)
    os.environ["HF_HUB_CACHE"] = str(models)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    sys.path.insert(0, str(ROOT))

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    source = ROOT / dataset["source"]["path"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != dataset["source"]["sha256"]:
        raise ValueError("The source CSV has changed since the reference answers were verified.")

    index = ROOT / "rag_output/vectordb"
    files = [dataset_path, source, *sorted(path for path in index.rglob("*") if path.is_file())]
    files.extend(ROOT / f"utils/{name}.py" for name in ("chatbot", "rag", "prompt", "llm", "embedding"))
    packages = ("torch", "transformers", "sentence-transformers", "chromadb", "bitsandbytes", "langchain-community")
    manifest = {
        "dataset": dataset["id"],
        "cases": len(dataset["cases"]),
        "python": sys.version.split()[0],
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="baseline-index-", dir=models, ignore_cleanup_errors=True) as directory:
        copy_dir = Path(directory).resolve(strict=True)
        if copy_dir.parent != models:
            raise RuntimeError(f"Unexpected temporary path: {copy_dir}")
        index_copy = copy_dir / "vectordb"
        shutil.copytree(index, index_copy)
        run_cases(dataset["cases"], output, index_copy, models)


if __name__ == "__main__":
    main()
