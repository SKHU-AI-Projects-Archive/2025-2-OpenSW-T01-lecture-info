"""Build and open the CSV-backed index alongside the historical TXT index."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from utils.catalog_retrieval import DETAIL_FIELDS, IDENTITY_FIELDS, REVIEW_FIELDS, row_document
from utils.course_catalog import COURSE_DATA, MISSING_VALUES, load_course_rows


ROOT = COURSE_DATA.parents[1]
INDEX_PATH = ROOT / "models/course-index-v2"
COLLECTION = "lecture_info_csv"
EMBEDDING_CACHE = ROOT / "models"


def source_documents(rows):
    from langchain_core.documents import Document

    for record, row in rows:
        source = {field: row[field] for field in IDENTITY_FIELDS}
        source["record"] = record
        for field in ("별점", *DETAIL_FIELDS):
            if field == "별점" or row[field] not in MISSING_VALUES:
                doc_id = f"{record}:{field}:1"
                yield Document(id=doc_id, page_content=row_document(row, (field,)),
                               metadata={**source, "type": field, "line": 1})
        for field in REVIEW_FIELDS:
            if row[field] in MISSING_VALUES:
                continue
            for line_number, line in enumerate(row[field].splitlines(), 1):
                if line.strip():
                    doc_id = f"{record}:{field}:{line_number}"
                    yield Document(id=doc_id, page_content=row_document({**row, field: line}, (field,)),
                                   metadata={**source, "type": field, "line": line_number})


def source_sha():
    return hashlib.sha256(COURSE_DATA.read_bytes()).hexdigest()


def open_source_index(path, embedding):
    from langchain_community.vectorstores import Chroma

    manifest = json.loads((path / "source-manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != source_sha():
        raise ValueError(f"CSV has changed. Build a fresh index at {path}.")
    store = Chroma(collection_name=COLLECTION, persist_directory=str(path), embedding_function=embedding)
    if store._collection.count() != manifest["documents"]:
        raise ValueError(f"Source index is incomplete: {path}")
    return store


def build_source_index(path, embedding):
    from langchain_community.vectorstores import Chroma

    if path.exists():
        raise FileExistsError(f"Choose a fresh output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Chroma keeps a handle open on Windows, so publish only a completed
    # manifest and leave an interrupted index distinguishable from a valid one.
    path.mkdir()
    sha = source_sha()
    rows = load_course_rows()
    documents = list(source_documents(rows))
    store = Chroma(collection_name=COLLECTION, persist_directory=str(path), embedding_function=embedding)
    store.add_documents(documents, ids=[doc.id for doc in documents])
    if store._collection.count() != len(documents) or source_sha() != sha:
        raise RuntimeError("The index is inconsistent with the source CSV.")
    manifest = {"source_sha256": sha, "records": len(rows), "documents": len(documents),
                "review_lines": sum(doc.metadata["type"] in REVIEW_FIELDS for doc in documents)}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path, delete=False) as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")
    Path(file.name).replace(path / "source-manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=INDEX_PATH)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_CACHE", str(EMBEDDING_CACHE))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    from utils.embedding import get_embedding_model

    embedding = get_embedding_model(cache_folder=str(EMBEDDING_CACHE), device=args.device)
    print(json.dumps(build_source_index(args.output, embedding), ensure_ascii=False))


if __name__ == "__main__":
    main()
