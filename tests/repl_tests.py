"""Exercise the REPL without a real model or NPU."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="echo-repl-") as temp:
        root = Path(temp)
        catalog = root / "catalog.json"
        library = root / "library"
        path = library / "models" / "fixture-npu"
        path.mkdir(parents=True)
        (library / "models" / "unrelated-npu").mkdir()
        files = ["config.json", "generation_config.json", "openvino_model.xml", "openvino_model.bin"]
        for name in files:
            (path / name).write_text('{"max_position_embeddings":2048}')
        catalog.write_text(json.dumps({
            "model_path": "models",
            "models": {"fixture": {
                "1b": {"name": path.name, "files": files, "default_context_length": 1024,
                       "details": {"think": True, "think_toggleable": True},
                       "params": {"NPUW_DEVICES": "NPU", "NPUW_FALLBACK_EXEC": False,
                                  "MIN_RESPONSE_LEN": 0,
                                  "test_gate": str(root / "gate")}},
                "broken": {"name": "unrelated-npu", "files": files},
                "missing": {"name": "missing-npu", "files": files},
            }},
        }))
        env = dict(os.environ, ECHO_MODEL_PATH="invalid", ECHO_CONTEXT_LENGTH="invalid")
        options = ["--models-file", str(catalog), "--model-path", str(library),
                   "--default-context", "512"]

        def run(*args, input=""):
            return subprocess.run([str(exe), "run", *args], cwd=root, env=env,
                                  input=input, capture_output=True, text=True, timeout=10)

        chat = run("fixture:1b", *options, input=(
            "/?\nrepl-history\ninvalid\nrepl-history\n/clear\n"
            "repl-history\ntemplate-default-thinking\n/bye\nrepl-history\n"
        ))
        assert chat.returncode == 0, chat
        assert chat.stdout.count("history=1\n") == 2 and chat.stdout.count("history=3\n") == 1, chat
        assert "Conversation cleared." in chat.stdout and "Show this help" in chat.stdout, chat
        assert "[thinking]\nnative template reasoning\n[answer]\nanswer" in chat.stdout, chat
        assert chat.stderr.count("[transport-fixture] loaded") == 1, chat
        assert "Input exceeds or violates model constraints" in chat.stderr, chat
        assert "ready on" not in chat.stderr, chat
        assert run("fixture-npu", *options).returncode == 0  # EOF
        missing = run("fixture:missing", *options)
        assert missing.returncode == 1 and "elm pull missing-npu" in missing.stderr, missing
        assert "Unknown option: --port" in run("fixture:1b", "--port", "18080").stderr
        assert "Usage: elm run MODEL" in run("--help").stdout
        interrupt_args = [str(exe), "run", "fixture:1b", *options]
        if os.name == "nt":
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            subprocess.run([sys.executable, __file__, "--interrupt", *interrupt_args],
                           cwd=root, env=env, startupinfo=startup,
                           creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=20, check=True)
        else:
            check_interrupt(interrupt_args)


def check_interrupt(args):
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **flags) as chat:
        try:
            chat.stdin.write(b"stream-hold\n")
            chat.stdin.flush()
            # The backend cannot finish until cancelled; seeing this text proves it was streamed.
            prefix = chat.stdout.read(len(b"Chatting with fixture-npu. Type /? for help.\r\n>>> first")
                                      - (os.name != "nt"))
            assert prefix.endswith(b">>> first"), prefix
            chat.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            output, errors = chat.communicate(b"repl-history\n/exit\n", timeout=8)
            assert chat.returncode == 0, (output, errors)
            assert b"[Cancelled]" in output and b"history=1" in output, (output, errors)
        finally:
            if chat.poll() is None:
                chat.kill()


if __name__ == "__main__":
    if sys.argv[1] == "--interrupt":
        check_interrupt(sys.argv[2:])
    else:
        main()
