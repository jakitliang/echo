"""Opt-in real Echo/NPU HTTP test. Never changes model, device or capacity.

Run on the Windows host against an already-ready service, passing its stderr
log. Synthetic session markers below are test data, not model metadata.
"""

import argparse
import http.client
import json
from pathlib import Path
import re
import socket
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    results = []

    def body(content, stream=False, max_tokens=24):
        return {"model": args.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0, "stream": stream,
                "chat_template_kwargs": {"enable_thinking": False}}

    def complete(content, expected):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=90)
        started = time.monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body(content)),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            assert response.status == 200, (response.status, raw)
            reply = json.loads(raw)["choices"][0]["message"]["content"]
            assert expected in reply, reply
            assert "A_SECRET_739281" not in reply, reply
            return {"reply": reply, "wall_ms": (time.monotonic() - started) * 1000}
        finally:
            conn.close()

    # First cancellation is cold with respect to prefix cache. The second follows
    # an intact completed shared-prefix request, exercising cache reuse conditions.
    filler = " Read these filler tokens carefully:" + " a" * 6000
    warm_prefix = " Read these filler tokens carefully:" + " a" * 640
    for name in ("cold-prefix", "after-completed-prefix"):
        if name == "after-completed-prefix":
            complete(warm_prefix + "\nReply with OK only.", "OK")
        before = args.log.read_text(encoding="utf-8", errors="replace")
        payload = json.dumps(body(filler + "\nPrivate A record: A_SECRET_739281. Reply OK.",
                                  stream=True)).encode()
        request = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                   f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                   "Connection: close\r\n\r\n").encode() + payload
        with socket.create_connection(("127.0.0.1", args.port), timeout=10) as conn:
            conn.sendall(request)
            conn.settimeout(0.75)
            try:
                early = conn.recv(1)
            except socket.timeout:
                early = b""
            else:
                raise AssertionError(f"Request ended/produced headers before cancellation: {early!r}")
            # Fully disconnect; do not half-close only the HTTP write side.
            disconnected = time.monotonic()
            conn.shutdown(socket.SHUT_RDWR)

        recovery = complete("Independent session B. Your record is B_582614. "
                            "Output B_582614 only.", "B_582614")
        after = args.log.read_text(encoding="utf-8", errors="replace")
        assert after.startswith(before), "service log was rotated during test"
        delta = after[len(before):]
        matches = re.findall(r'\[echo-prefill-cancel\] (\{[^\r\n]+\})', delta)
        assert len(matches) == 1, delta
        progress = json.loads(matches[0])
        assert 0 < progress["stored"] < progress["total"], progress
        assert '"event":"cancelled_request_reset"' in delta, delta
        assert '"compiled_model_reused":true' in delta, delta
        assert '"event":"released"' not in delta, "unexpected capacity teardown"
        assert '"event":"loaded"' not in delta, "unexpected model compilation"
        result = {"name": name, "prefill_progress_at_cancel": progress,
                  "no_response_bytes_before_disconnect": True,
                  "recovery": recovery,
                  "disconnect_to_recovery_complete_ms": (time.monotonic() - disconnected) * 1000}
        results.append(result)
        print(json.dumps(result), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"passed": True, "model": args.model, "cases": results},
                                      indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()