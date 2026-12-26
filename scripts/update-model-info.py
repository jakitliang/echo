import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def file_record(path):
    size = path.stat().st_size
    large = size >= 10 * 1024 * 1024
    blob = hashlib.sha1(f"blob {size}\0".encode())
    content = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            (content if large else blob).update(chunk)
    record = {"type": "file"}
    if large:
        digest = content.hexdigest()
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {size}\n".encode()
        blob = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer)
        record["lfs"] = {"oid": digest, "size": size, "pointerSize": len(pointer)}
    record.update(oid=blob.hexdigest(), size=size, path=path.name)
    return record


def main():
    parser = argparse.ArgumentParser(description="Build the EchoLM file manifest from verified local IR exports.")
    parser.add_argument("--model-dir", action="append", type=Path, required=True,
                        help="OpenVINO export directory named for a model in model_list.json; repeat per model.")
    parser.add_argument("--check", action="store_true", help="Compare with the existing manifest instead of writing.")
    args = parser.parse_args()
    directories = {path.name: path for path in args.model_dir}
    if len(directories) != len(args.model_dir):
        parser.error("Duplicate model directory name")
    catalog = json.loads((ROOT / "model_list.json").read_text(encoding="utf-8"))
    result = {}
    for family, variants in catalog["models"].items():
        for variant, entry in variants.items():
            name = entry["name"]
            model = directories.pop(name, None)
            if model is None:
                parser.error(f"Missing --model-dir for {name}")
            result[f"{family}:{variant}"] = [
                file_record(model / filename) for filename in sorted(entry["files"])
            ]
    if directories:
        parser.error(f"Unknown model directories: {', '.join(directories)}")
    manifest = ROOT / "model_info.json"
    if args.check:
        if json.loads(manifest.read_text(encoding="utf-8")) != result:
            raise SystemExit("model_info.json differs from the listed model files")
    else:
        manifest.write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
