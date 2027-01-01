"""Check offline catalog listing with missing, partial and complete model folders."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="echo-list-") as temp:
        root = Path(temp)
        library = root / "library"
        env = dict(os.environ, ECHO_MODEL_PATH=str(library), ECHO_CONTEXT_LENGTH="not-for-list")

        def run(*args, success=True):
            result = subprocess.run([str(exe), "list", *args], cwd=root, env=env,
                                    capture_output=True, text=True, timeout=10)
            assert (result.returncode == 0) == success, result.stdout + result.stderr
            assert not (result.stderr if success else result.stdout)
            return result.stdout if success else result.stderr

        assert "Usage: elm list" in run("--help")
        assert "No matching models." in run("--filter", "installed")
        bundled = json.loads(run("-j"))["models"]
        entries = {(row["name"], row["id"]) for row in bundled}
        assert ("lfm2.5:1.2b", "lfm2.5-1.2b-npu") in entries
        assert ("lfm2.5:1.2b-thinking", "lfm2.5-1.2b-thinking-npu") in entries
        assert ("lfm2.5:2.6b", "lfm2.5-2.6b-npu") in entries
        assert all(row["name"] != "lfm3:1.7b" and row["id"] != "lfm3-1.7b-npu"
                   for row in bundled)
        assert all(row["status"] == "not-installed" for row in bundled)
        assert not library.exists()
        assert "--filter must be" in run("--filter", "unknown", success=False)
        assert "Unknown option" in run("lfm2.5:1.2b", success=False)

        files = ["config.json", "generation_config.json", "openvino_model.xml", "openvino_model.bin"]
        tags = ("complete", "partial", "missing")
        catalog = root / "custom.json"
        catalog.write_text(json.dumps({
            "model_path": "exports/models",
            "models": {"fixture": {tag: {"name": tag, "files": files} for tag in tags}},
        }), encoding="utf-8")
        args = ("--models-file", str(catalog))
        for tag in ("complete", "partial"):
            model = library / "exports" / "models" / tag
            model.mkdir(parents=True)
            for name in files if tag == "complete" else files[:1]:
                (model / name).touch()
        staged = library / "exports" / "models" / ".elm-pull" / "missing" / "ready"
        staged.mkdir(parents=True)
        for name in files:
            (staged / name).touch()
        statuses = {"complete": "installed", "partial": "incomplete", "missing": "not-installed"}
        expected = {tag: {"name": f"fixture:{tag}", "id": tag, "status": statuses[tag],
                          "installed": tag == "complete"} for tag in tags}
        assert {row["id"]: row for row in json.loads(run(*args, "--json"))["models"]} == expected
        assert json.loads(run(*args, "--json", "--filter=installed"))["models"] == [expected["complete"]]
        assert json.loads(run(*args, "--json", "--model-path", str(root / "other")))["models"] == [
            {**expected[tag], "status": "not-installed", "installed": False} for tag in sorted(tags)]
        assert "--model-path must be an absolute directory" in run(
            "--model-path", "relative", success=False)
        assert json.loads(run(*args, "-j", "--filter", "not-installed"))["models"] == [
            expected["missing"], expected["partial"]]
        text = run(*args, "--filter", "all")
        for tag in tags:
            assert f"fixture:{tag} ({tag}) [{statuses[tag]}]" in text


if __name__ == "__main__":
    main()
