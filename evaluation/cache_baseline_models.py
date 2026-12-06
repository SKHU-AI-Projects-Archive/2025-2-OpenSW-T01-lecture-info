import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    ("Qwen/Qwen3-4B", ("merges.txt", "vocab.json", "model.safetensors.index.json")),
    ("Snowflake/snowflake-arctic-embed-l-v2.0", ("modules.json", "1_Pooling/config.json", "model.safetensors")),
)


def main():
    parser = argparse.ArgumentParser(description="Cache the exact model revisions from the baseline run.")
    parser.add_argument("--check", action="store_true", help="Verify the local cache without downloading.")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    models_dir = ROOT / "models"
    manifest = ROOT / "evaluation/runs/baseline-v1/manifest.json"
    revisions = json.loads(manifest.read_text(encoding="utf-8"))["model_revisions"]

    for model_id, extra_files in MODELS:
        cache_key = "models--" + model_id.replace("/", "--")
        revision = revisions[cache_key]
        snapshot = Path(snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=models_dir,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.py", "merges.txt", "vocab.txt"],
            local_files_only=args.check,
            max_workers=1 if os.name == "nt" else 8,
            token=False,
        ))
        required = ["config.json", "tokenizer.json", "tokenizer_config.json", *extra_files]
        weights_index = snapshot / "model.safetensors.index.json"
        if weights_index.is_file():
            weights = json.loads(weights_index.read_text(encoding="utf-8"))["weight_map"]
            required.extend(sorted(set(weights.values())))
        missing = [name for name in required if not (snapshot / name).is_file() or not (snapshot / name).stat().st_size]
        if missing:
            raise FileNotFoundError(f"Incomplete snapshot for {model_id}: {', '.join(missing)}")

        # The app resolves the model ID offline using the local main reference.
        ref = models_dir / cache_key / "refs/main"
        if args.check:
            if not ref.is_file() or ref.read_text(encoding="utf-8").strip() != revision:
                raise ValueError(f"Local main for {model_id} must point to {revision}. Run this script without --check.")
        else:
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(revision, encoding="utf-8")
        print(f"{model_id} {revision}")


if __name__ == "__main__":
    main()
