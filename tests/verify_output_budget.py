"""Opt-in real NPU regression for omitted vs explicit output budgets.

Only synthetic prompts are used. Does not edit model/service configuration.
"""

import argparse
import http.client
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--expect-legacy", action="store_true")
    args = parser.parse_args()
    cases = []

    def request(name, content, **options):
        body = {"model": args.model, "temperature": 0,
                "messages": [{"role": "user", "content": content}], **options}
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=240)
        started = time.monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            assert response.status == 200, (response.status, raw)
            result = json.loads(raw)
            case = {"name": name, "request": body, "response": result,
                    "wall_ms": (time.monotonic() - started) * 1000}
            cases.append(case)
            print(json.dumps({"name": name, "wall_ms": case["wall_ms"],
                              "finish_reason": result["choices"][0]["finish_reason"],
                              "usage": result["usage"],
                              "reasoning_chars": len(result["choices"][0]["message"].get("reasoning_content", "")),
                              "content_tail": result["choices"][0]["message"].get("content", "")[-60:]}), flush=True)
            return result
        finally:
            conn.close()

    # Default Thinking remains controlled by the model's JSON/template. We omit
    # both max_tokens and the Thinking override, just as a default client can.
    prompt = "按顺序列出1到160的所有整数，用英文逗号分隔，数字不要省略。最后单独写END。"
    result = request("omitted-output-default-thinking", prompt)
    choice = result["choices"][0]
    try:
        if args.expect_legacy:
            assert choice["finish_reason"] == "length", choice
            assert result["usage"]["completion_tokens"] <= 256, result["usage"]
            assert not choice["message"].get("content", "").rstrip().endswith("END"), choice
        else:
            assert choice["finish_reason"] == "stop", choice
            assert result["usage"]["completion_tokens"] > 256, result["usage"]
            assert choice["message"].get("content", "").rstrip().endswith("END"), choice
            assert choice["message"].get("reasoning_content"), choice
            result = request("explicit-limit-still-enforced", prompt, max_tokens=16,
                             chat_template_kwargs={"enable_thinking": False})
            assert result["choices"][0]["finish_reason"] == "length", result
            assert result["usage"]["completion_tokens"] <= 16, result["usage"]
            result = request("omitted-after-explicit-limit", "1+1等于几？只输出数字。",
                             chat_template_kwargs={"enable_thinking": False})
            assert result["choices"][0]["finish_reason"] == "stop", result
            assert "2" in result["choices"][0]["message"].get("content", ""), result
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"expected_legacy": args.expect_legacy, "cases": cases},
                                          ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()