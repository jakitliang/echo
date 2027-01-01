"""Exercise the Windows pull CLI without networking or an NPU."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="echo-pull-") as temp:
        root = Path(temp)
        library = root / "library"
        env = dict(os.environ, ECHO_MODEL_PATH=str(library), ECHO_CONTEXT_LENGTH="not-for-pull")

        def run(command, *args, success=True):
            result = subprocess.run(
                [str(exe), command, *args], cwd=root, env=env,
                capture_output=True, text=True, timeout=20,
            )
            assert (result.returncode == 0) == success, result.stdout + result.stderr
            return result.stdout + result.stderr

        def pull(*args, success=True):
            return run("pull", *args, success=success)

        assert "Unknown model" in pull("no-such-model", success=False)
        for tag in ("qwen3:4b", "qwen3:1.7b", "lfm2.5:1.2b", "minicpm5:2b"):
            assert "Total download: up to " in pull(tag, "--dry-run")
        for tag in ("lfm3:1.7b", "lfm3-1.7b-npu"):
            assert "Unknown model" in pull(tag, "--dry-run", success=False)
            assert "Unknown model" in run("check", tag, success=False)
        assert "678444114 bytes" in pull("lfm2.5-1.2b-npu", "--dry-run")
        for name in ("lfm2.5:2.6b", "lfm2.5-2.6b-npu"):
            assert "Total download: up to 1549631199 bytes" in pull(name, "--dry-run")
        local_check = run("check", "lfm2.5-2.6b-npu", success=False)
        assert "openvino_model.bin: missing" in local_check and "Model verification failed." in local_check
        for name in ("lfm2.5:1.2b-thinking", "lfm2.5-1.2b-thinking-npu"):
            assert "Total download: up to 678444162 bytes" in pull(name, "--dry-run")
        thinking_check = run("check", "lfm2.5-1.2b-thinking-npu", success=False)
        assert "openvino_model.bin: missing" in thinking_check
        assert not library.exists()

        revision = "a" * 40
        files = {
            "config.json": b'{"max_position_embeddings":2048}',
            "generation_config.json": b"{}",
            "openvino_model.xml": b"<net/>",
            "openvino_model.bin": b"test weights",
        }
        tag = "fixture:1b"
        catalog = root / "custom.json"
        catalog.write_text(json.dumps({
            "model_path": "models",
            "models": {"fixture": {"1b": {
                "name": "fixture-npu",
                "files": list(files),
                "source": {"repo": "example/fixture", "revision": revision},
            }}},
        }), encoding="utf-8")
        records = []
        for name, content in files.items():
            oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            record = dict(type="file", path=name, size=len(content), oid=oid)
            if name.endswith(".bin"):
                record["lfs"] = dict(size=len(content), oid=hashlib.sha256(content).hexdigest())
            records.append(record)
        manifest = root / "model_info.json"
        manifest.write_text(json.dumps({tag: records}), encoding="utf-8")
        override = root / "override library"
        args = ("--models-file", str(catalog), "--model-path", str(override))

        result = run("check", tag, *args, success=False)
        assert "config.json: missing" in result and not override.exists()
        models = override / "models"
        work = models / ".elm-pull" / "fixture-npu" / revision
        ready = work / "ready"
        parts = work / "partial"
        target = models / "fixture-npu"
        ready.mkdir(parents=True)
        parts.mkdir()
        for name, content in files.items():
            if name.endswith(".bin"):
                (parts / (name + ".part")).write_bytes(content)
            else:
                (ready / name).write_bytes(content)
        assert not target.exists()
        result = pull(tag, *args)
        assert "Reusing verified config.json" in result
        assert "Verified openvino_model.bin" in result
        assert "Installed fixture-npu" in result and "Downloading" not in result
        assert not ready.exists() and not list(parts.iterdir())
        assert {item.name: item.read_bytes() for item in target.iterdir()} == files
        assert not library.exists()
        assert "Already installed and verified; download: 0 bytes" in pull("fixture-npu", *args)
        assert "Model verification passed." in run("check", "fixture-npu", *args)

        # A same-length change must fail the digest check without modifying the existing install.
        (target / "generation_config.json").write_bytes(b"[]")
        result = pull(tag, *args, success=False)
        assert "not overwriting" in result
        assert (target / "generation_config.json").read_bytes() == b"[]"
        assert (target / "openvino_model.bin").read_bytes() == files["openvino_model.bin"]

        (target / "openvino_model.xml").unlink()
        (target / "openvino_model.bin").write_bytes(b"short")
        result = run("check", tag, *args, success=False)
        assert "generation_config.json: hash mismatch" in result
        assert "openvino_model.xml: missing" in result
        assert "openvino_model.bin: size mismatch" in result
        preview = pull(tag, *args, "--repair", "--dry-run", "--quiet")
        assert "Total download: up to 20 bytes" in preview and "  config.json" not in preview
        assert not ready.exists() and not (target / "openvino_model.xml").exists()

        ready.mkdir()
        for name in ("generation_config.json", "openvino_model.xml", "openvino_model.bin"):
            (ready / name).write_bytes(files[name])
        # Preserve good files and unrelated content even when the staging area has a known stale file.
        (ready / "config.json").write_bytes(b"stale")
        original = (target / "config.json").stat()
        (target / "notes.txt").write_bytes(b"keep")
        assert pull(tag, *args, "--repair", "--quiet") == "Repaired fixture-npu (3 files)\n"
        assert "Model verification passed." in run("check", tag, *args)
        assert (target / "config.json").stat().st_mtime_ns == original.st_mtime_ns
        assert (target / "notes.txt").read_bytes() == b"keep"

        records[0]["oid"] = "not-a-digest"
        manifest.write_text(json.dumps({tag: records}), encoding="utf-8")
        assert "Invalid file digest" in pull(tag, *args, success=False)


if __name__ == "__main__":
    main()
