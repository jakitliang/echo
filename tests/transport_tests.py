"""Independent HTTP tests. Test backend output is not NPU inference evidence."""

import contextlib
import http.client
import json
import os
import pathlib
import queue
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest


EXECUTABLE = str(pathlib.Path(sys.argv.pop(1)).resolve())


class TransportFixture(unittest.TestCase):
    server_args = ()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="echo-transport-")
        self.gate = pathlib.Path(self.directory.name) / "release"
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        self.events = queue.Queue()
        self.log = []
        multi_model = getattr(self, "catalog_mode", False)
        model_ids = ["qwen3-4b-npu"]
        if multi_model:
            model_ids.extend(["qwen3-1.7b-npu", "lfm3-1.7b-npu", "lfm2.5-1.2b-npu",
                              "minicpm5-2b-npu", "unsupported"])
        root = pathlib.Path(self.directory.name)
        variants = {}
        files = ["openvino_model.xml", "openvino_model.bin", "config.json", "generation_config.json"]
        for index, model_id in enumerate(model_ids):
            path = root / "exports" / model_id
            path.mkdir(parents=True)
            for name in files:
                (path / name).write_text(json.dumps({"max_position_embeddings": 32768})
                                         if name == "config.json" else "{}")
            requested = 32767
            if multi_model and model_id != "unsupported":
                requested = 4096 if model_id == "qwen3-1.7b-npu" else 8192
            codec = {"lfm3-1.7b-npu": "lfm3", "lfm2.5-1.2b-npu": "lfm2.5",
                     "minicpm5-2b-npu": "minicpm5"}.get(model_id, "default")
            variants[str(index)] = {"name": model_id, "files": files, "default_context_length": requested,
                                  "tools": model_id not in {"unsupported", "qwen3-1.7b-npu"},
                                  "chat_codec": codec,
                                  "details": {"think": model_id not in {"unsupported", "lfm2.5-1.2b-npu"},
                                              "think_toggleable": model_id.startswith(("qwen3", "minicpm5"))},
                                  "params": {"NPUW_DEVICES": "NPU", "NPUW_FALLBACK_EXEC": False,
                                             "MIN_RESPONSE_LEN": 0, "test_gate": str(self.gate)}}
        catalog = root / "models.json"
        catalog.write_text(json.dumps({"model_path": "exports", "models": {"fixture": variants}}))
        self.env = {key: value for key, value in os.environ.items() if not key.upper().startswith("ECHO_")}
        self.env["ECHO_MODEL_PATH"] = str(root)
        self.process = subprocess.Popen(
            [EXECUTABLE, "serve", model_ids[0], "--models-file", str(catalog), "--port",
             str(self.port), *self.server_args],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            env=self.env,
        )
        self.reader = threading.Thread(target=self.read_log, daemon=True)
        self.reader.start()
        self.clients = []
        self.wait_event("ready on")

    def read_log(self):
        for line in self.process.stderr:
            self.events.put(line.rstrip())

    def wait_event(self, text, timeout=5):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.fail(f"Missing event {text!r}; logs: {self.log}")
            try:
                line = self.events.get(timeout=remaining)
            except queue.Empty:
                self.fail(f"Missing event {text!r}; logs: {self.log}")
            self.log.append(line)
            if text in line:
                return line

    def tearDown(self):
        for client in self.clients:
            client.close()
        self.gate.touch()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.reader.join(timeout=5)
        self.process.stderr.close()
        self.directory.cleanup()

    def connect(self):
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.clients.append(client)
        return client

    def submit(self, command="answer", stream=False, *, headers=None, **extra):
        body = {"model": "qwen3-4b-npu", "messages": [{"role": "user", "content": command}],
                "stream": stream, "max_tokens": 32, **extra}
        client = self.connect()
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json", **(headers or {})})
        return client

    def answer(self):
        response = self.submit().getresponse()
        self.assertEqual(response.status, 200)
        body = json.loads(response.read())
        self.assertEqual(body["choices"][0]["message"]["content"], "2")
        return body

    def preflight(self, origin, target="/v1/chat/completions", method="POST"):
        client = self.connect()
        client.request("OPTIONS", target, headers={
            "Origin": origin, "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type",
        })
        return client.getresponse()


class CorsAllowlistTests(TransportFixture):
    server_args = ("--cors-origins", "http://localhost:3000,https://app.example")

    def test_preflight(self):
        response = self.preflight("https://app.example")
        self.assertEqual(response.status, 204)
        self.assertEqual(response.getheader("Access-Control-Allow-Origin"), "https://app.example")
        self.assertEqual(response.getheader("Access-Control-Allow-Methods"), "POST")
        self.assertEqual(response.getheader("Access-Control-Allow-Headers").lower(),
                         "authorization, content-type")
        self.assertEqual(response.read(), b"")
        response = self.preflight("http://localhost:3000", "/v1/models", "GET")
        self.assertEqual(response.status, 204)
        self.assertEqual(response.getheader("Access-Control-Allow-Methods"), "GET")
        self.assertEqual(self.preflight("http://localhost:3000", method="DELETE").status, 403)
        self.assertEqual(self.preflight("http://localhost:3000", "/other").status, 404)
        response = self.preflight("http://localhost:3001")
        self.assertEqual(response.status, 403)
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))

    def test_json_sse_and_error_headers(self):
        origin = "http://localhost:3000"
        for stream, extra, status in ((False, {}, 200), (True, {}, 200),
                                      (False, {"model": "unknown"}, 400)):
            with self.subTest(stream=stream, status=status):
                response = self.submit(stream=stream, headers={"Origin": origin}, **extra).getresponse()
                self.assertEqual(response.status, status)
                self.assertEqual(response.getheader("Access-Control-Allow-Origin"), origin)
                self.assertEqual(response.getheader("Vary"), "Origin")
                self.assertIsNone(response.getheader("Access-Control-Allow-Credentials"))
                if stream:
                    self.assertIn(b"data: [DONE]", response.read())
        response = self.submit(headers={"Origin": "http://localhost:3001"}).getresponse()
        self.assertEqual(response.status, 200)
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))


class CorsWildcardTests(TransportFixture):
    server_args = ("--cors-origins", "*")

    def test_wildcard(self):
        origin = "https://browser.example"
        response = self.preflight(origin)
        self.assertEqual(response.status, 204)
        self.assertEqual(response.getheader("Access-Control-Allow-Origin"), "*")
        response = self.submit(headers={"Origin": origin}).getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Access-Control-Allow-Origin"), "*")
        self.assertIsNone(self.submit().getresponse().getheader("Access-Control-Allow-Origin"))


class TransportTests(TransportFixture):
    def test_cors_disabled_by_default(self):
        origin = "https://browser.example"
        self.assertEqual(self.preflight(origin).status, 404)
        response = self.submit(headers={"Origin": origin}).getresponse()
        self.assertEqual(response.status, 200)
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))

    def test_invalid_cors_origins(self):
        for value in ("http://localhost:3000/path", "*,https://app.example"):
            result = subprocess.run([EXECUTABLE, "serve", "--cors-origins", value],
                                    capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--cors-origins expects", result.stderr)

    def test_sse_framing_and_completion(self):
        response = self.submit(stream=True).getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Transfer-Encoding"), "chunked")
        events = [line[6:] for line in response.read().decode().splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(value) for value in events[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(text, "2")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_thinking_capability_discovery(self):
        client = self.connect()
        client.request("GET", "/v1/models")
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        models = {model["id"]: model for model in json.loads(response.read())["data"]}
        self.assertIs(models["qwen3-4b-npu"]["supports_thinking"], True)
        if getattr(self, "catalog_mode", False):
            self.assertIs(models["lfm3-1.7b-npu"]["supports_thinking"], True)
            self.assertIs(models["lfm3-1.7b-npu"]["thinking_required"], True)
            self.assertIs(models["unsupported"]["supports_thinking"], False)

    def test_context_capacity_protocol(self):
        if getattr(self, "catalog_mode", False):
            client = self.connect()
            client.request("GET", "/v1/models")
            models = json.loads(client.getresponse().read())["data"]
            self.assertEqual(models[0]["context_capacity"], {
                "max": 32767, "default": 8192, "request_parameter": "num_ctx",
                "source": "compiled_config"})
            self.assertEqual(models[1]["context_capacity"]["default"], 4096)
            self.assertEqual(models[-1]["context_capacity"]["default"], 32767)
        client = self.connect()
        client.request("GET", "/v1/models")
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        for model in json.loads(response.read())["data"]:
            self.assertEqual(model["context_mode"], "request_limit")
            self.assertNotIn("context_budget_mode", model)
            self.assertEqual(model["context_capacity"]["request_parameter"], "num_ctx")
            self.assertEqual(model["context_capacity"]["source"], "compiled_config")
            self.assertEqual(model["compiled_context_length"], model["context_capacity"]["default"])
        for value in (None, 0, -1, True, False, 1.5, 8192.0, "8192", "Auto", {}, [],
                      2147483648, 18446744073709551615, -9223372036854775808, 1e100, 32768,
                      2147483647):
            with self.subTest(num_ctx=value):
                response = self.submit(num_ctx=value).getresponse()
                self.assertEqual(response.status, 400)
                error = json.loads(response.read())["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertIn("num_ctx", error["message"])
        response = self.submit(num_ctx=8191).getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        self.answer()

    def test_context_selects_pipeline_and_auto_restores_startup_window(self):
        default = 8192 if getattr(self, "catalog_mode", False) else 32767
        marker = "[transport-fixture] loaded prompt="
        self.assertEqual([line.split(" slots=")[0] for line in self.log if marker in line],
                         [f"{marker}{default + 1}"])
        for extra in ({"num_ctx": 16384}, {"num_ctx": 16384}, {}):
            response = self.submit(**extra).getresponse()
            self.assertEqual(response.status, 200)
            response.read()
        self.wait_event(f"{marker}{default + 1} ")
        self.assertEqual([line.split(" slots=")[0] for line in self.log if marker in line],
                         [f"{marker}{default + 1}", f"{marker}16385", f"{marker}{default + 1}"])

    def test_obsolete_context_budget_rejected_even_with_num_ctx(self):
        for value in (None, 8192, "Auto"):
            for extra in ({}, {"num_ctx": 8192}):
                response = self.submit(context_budget=value, **extra).getresponse()
                self.assertEqual(response.status, 400)
                error = json.loads(response.read())["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertIn("context_budget", error["message"])
                self.assertIn("num_ctx", error["message"])
        self.answer()

    def test_explicit_quota_exact_prompt_plus_output_and_recovery(self):
        for stream in (False, True):
            for prompt, output, limit, status in ((32, 32, 64, 200), (33, 32, 64, 400),
                                                (64, 1, 64, 400), (65, 1, 64, 400),
                                                (1, 64, 64, 400), (1, 65, 64, 400)):
                with self.subTest(prompt=prompt, output=output, limit=limit, stream=stream):
                    response = self.submit(f"prompt-tokens:{prompt}", max_tokens=output,
                                           num_ctx=limit, stream=stream).getresponse()
                    self.assertEqual(response.status, status)
                    response.read()
        self.answer()

    def test_auto_resets_default_after_explicit_and_invalid_requests(self):
        default = 8192 if getattr(self, "catalog_mode", False) else 32767
        for stream in (False, True):
            for limit in (64, 16383, 32767, 32768):
                response = self.submit(num_ctx=limit, stream=stream).getresponse()
                self.assertEqual(response.status, 400 if limit > 32767 else 200)
                response.read()
                # Auto is omission, not null/zero/a string, and always resolves anew.
                for prompt, status in ((default - 32, 200), (default - 31, 400)):
                    response = self.submit(f"prompt-tokens:{prompt}", stream=stream).getresponse()
                    self.assertEqual(response.status, status)
                    response.read()
        self.answer()

    def test_default_output_limit_does_not_require_full_budget_to_fit(self):
        # Bypass submit()'s explicit32 fixture budget. No model-name-derived
        # production capacity: these are synthetic fixture token counts only.
        for output_key in (None, "max_tokens", "max_completion_tokens"):
            body = {"model": "qwen3-4b-npu", "num_ctx": 64,
                    "messages": [{"role": "user", "content": "prompt-tokens:40"}]}
            if output_key:
                body[output_key] = 32
            client = self.connect()
            client.request("POST", "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json"})
            response = client.getresponse()
            self.assertEqual(response.status, 400 if output_key else 200)
            response.read()
        self.answer()

    def test_default_context_applied_and_explicit_num_ctx_overrides(self):
        if not getattr(self, "catalog_mode", False):
            self.skipTest("Per-model defaults require a catalog")
        response = self.submit(max_tokens=9000).getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        response = self.submit(max_tokens=9000, num_ctx=16383).getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        response = self.submit(max_tokens=9000).getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        response = self.submit(model="qwen3-1.7b-npu", max_tokens=5000).getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        self.answer()

    def test_queued_requests_keep_independent_quotas(self):
        default = 8192 if getattr(self, "catalog_mode", False) else 32767
        active = self.submit("hold", num_ctx=64)
        self.wait_event("generating")
        pending = []
        for prompt, extra, status in ((default - 32, {}, 200),
                                      (default - 31, {}, 400),
                                      (96, {"num_ctx": 128}, 200)):
            pending.append((self.submit(f"prompt-tokens:{prompt}", **extra), status))
            self.wait_event("queued")
        self.gate.touch()
        for client, status in [(active, 200), *pending]:
            response = client.getresponse()
            self.assertEqual(response.status, status)
            response.read()
        self.answer()

    def test_invalid_default_context_rejected_at_startup(self):
        if not getattr(self, "catalog_mode", False):
            self.skipTest("Per-model defaults require a catalog")
        source = pathlib.Path(self.directory.name) / "models.json"
        document = json.loads(source.read_text())
        invalid = pathlib.Path(self.directory.name) / "invalid-default.json"
        for value in (0, -1, True, 1.5, "8192", 2147483648):
            document["models"]["fixture"]["0"]["default_context_length"] = value
            invalid.write_text(json.dumps(document))
            result = subprocess.run([EXECUTABLE, "serve", "--models-file", str(invalid)],
                                    capture_output=True, text=True, timeout=5, env=self.env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("default_context", result.stderr)

    def test_bounded_queue_and_io_responsiveness(self):
        clients = [self.submit("hold")]
        self.wait_event("generating")
        for _ in range(3):
            clients.append(self.submit("hold"))
            self.wait_event("queued")
        response = self.submit().getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        health = self.connect()
        health.request("GET", "/health")
        response = health.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        self.gate.touch()
        for client in clients:
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "2")
        self.answer()

    def test_connection_limit_and_slot_reuse(self):
        with contextlib.ExitStack() as sockets:
            held = [sockets.enter_context(socket.create_connection(("127.0.0.1", self.port), timeout=2))
                    for _ in range(32)]
            for peer in held:
                peer.sendall(b"GET /health HTTP/1.1\r\n")
            with socket.create_connection(("127.0.0.1", self.port), timeout=2) as extra:
                try:
                    self.assertEqual(extra.recv(1), b"")
                except ConnectionResetError:
                    pass
            held[0].sendall(b"Host: localhost\r\n\r\n")
            with held[0].makefile("rb") as response:
                self.assertIn(b"200 OK", response.read())
            self.answer()

    def test_omitted_model_uses_startup_default(self):
        client = self.connect()
        body = {"messages": [{"role": "user", "content": "answer"}], "max_tokens": 4}
        client.request("POST", "/v1/chat/completions", json.dumps(body))
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["model"], "qwen3-4b-npu")

    def test_preoutput_disconnect_and_recovery(self):
        client = self.submit("hold")
        self.wait_event("generating")
        client.sock.shutdown(socket.SHUT_RDWR)
        client.close()
        self.wait_event("cancelled")
        reply = self.answer()
        self.wait_event(reply["id"] + " completed")
        self.assertEqual(sum("[transport-fixture] loaded prompt=" in line for line in self.log), 1)

    def test_decode_disconnect_and_recovery(self):
        client = self.submit("stream-hold", stream=True)
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        while True:
            line = response.readline()
            self.assertTrue(line, "stream ended before first content")
            if line.startswith(b"data: ") and b'"content":"first"' in line:
                break
        # HTTPConnection may hand ownership of a Connection:close socket to response.
        response.close()
        client.close()
        self.wait_event("cancelled")
        self.answer()

    def test_queued_disconnect_is_skipped(self):
        active = self.submit("hold")
        self.wait_event("generating")
        queued = self.submit("fail")
        queued_line = self.wait_event("queued")
        # Consume the active request's already queued log if still pending.
        # Its generating barrier above consumed it, so this is the second request.
        queued_id = queued_line.split()[1]
        queued.sock.shutdown(socket.SHUT_RDWR)
        queued.close()
        self.wait_event(queued_id + " client-disconnected")
        # Recovery is admitted after disconnect; the closed queued session must
        # never call its deliberately failing backend command.
        recovery = self.submit()
        self.wait_event("queued")
        self.gate.touch()
        response = active.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        response = recovery.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "2")
        self.wait_event(queued_id + " cancelled")
        self.assertFalse(any(queued_id + " generating" in line for line in self.log))

    def test_constraint_rejection_does_not_poison_backend(self):
        response = self.submit("invalid").getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        self.answer()

    def test_sdk_error_fails_closed(self):
        response = self.submit("fail").getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        health = self.connect()
        health.request("GET", "/health")
        response = health.getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        response = self.submit().getresponse()
        self.assertEqual(response.status, 503)
        response.read()

    def test_protocol_output_error_does_not_poison_backend(self):
        tools = [{"type": "function", "function": {"name": "test"}}]
        response = self.submit("malformed-tool", stream=True, tools=tools).getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        self.answer()

    def test_generation_size_limit_and_recovery(self):
        response = self.submit("oversize").getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        self.answer()

    def test_error_after_sse_headers_is_an_error_event(self):
        tools = [{"type": "function", "function": {"name": "test"}}]
        response = self.submit("partial-malformed-tool", stream=True, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        events = [line[6:] for line in response.read().decode().splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        self.assertTrue(any("error" in json.loads(value) for value in events[:-1]))
        self.answer()

    def test_invalid_json_does_not_reach_backend(self):
        client = self.connect()
        client.request("POST", "/v1/chat/completions", "{bad", {"Content-Type": "application/json"})
        response = client.getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        self.answer()

    @unittest.skipIf(sys.platform == "win32", "Windows console control events need separate coverage")
    def test_cooperative_signal_shutdown(self):
        self.submit("hold")
        self.wait_event("generating")
        self.process.send_signal(signal.SIGTERM)
        self.assertEqual(self.process.wait(timeout=5), 0)
        self.wait_event("stopped")


class CatalogTests(TransportTests):
    """Same transport invariants, plus serialized catalog switching. No NPU evidence."""
    catalog_mode = True

    def test_legacy_single_model_flags_are_rejected(self):
        for flag in ("--config", "--supports-thinking", "--model-id"):
            with self.subTest(flag=flag):
                result = subprocess.run([EXECUTABLE, "serve", flag, "value"],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"Unknown option: {flag}", result.stderr)

    def test_tool_capability_enforced(self):
        model = "qwen3-1.7b-npu"
        tools = [{"type": "function", "function": {"name": "test"}}]
        for extra in ({"tools": tools}, {"messages": [{"role": "tool", "content": "value"}]}):
            response = self.submit(model=model, **extra).getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("does not support tools", json.loads(response.read())["error"]["message"])
        response = self.submit(model=model, tools=tools, tool_choice="none").getresponse()
        self.assertEqual(response.status, 200)
        response.read()

    def test_options_without_serve_are_rejected(self):
        result = subprocess.run([EXECUTABLE, "--port", "18080"],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Unknown command: --port", result.stderr)

    def test_legacy_catalog_is_rejected(self):
        path = pathlib.Path(self.directory.name) / "legacy.json"
        path.write_text(json.dumps({"models": [{"id": "qwen3-4b-npu", "path": "unused",
                                                "config": "unused.json"}]}))
        result = subprocess.run([EXECUTABLE, "serve", "--models-file", str(path)],
                                capture_output=True, text=True, timeout=5, env=self.env)
        self.assertEqual(result.returncode, 1)
        self.assertIn("legacy catalogs are not supported", result.stderr)

    def test_native_startup_from_another_directory(self):
        root = pathlib.Path(self.directory.name)
        package = root / "portable Echo \u6d4b\u8bd5"
        bin_dir = package / "bin"
        bin_dir.mkdir(parents=True)
        executable = shutil.copy2(EXECUTABLE, bin_dir)
        catalog = json.loads((root / "models.json").read_text())
        default_model = "lfm2.5-1.2b-npu"
        variants = catalog["models"]["fixture"]
        default_key = next(key for key, value in variants.items() if value["name"] == default_model)
        catalog["models"]["lfm2.5"] = {"1.2b": variants.pop(default_key)}
        (bin_dir / "model_list.json").write_text(json.dumps(catalog))
        (package / "model_list.json").write_text("{}")
        cwd = root / "caller"
        cwd.mkdir()
        (cwd / "model_list.json").write_text("{}")
        library = root / "models \u6a21\u578b"
        shutil.copytree(root / "exports", library / "exports")
        env = {**self.env, "ECHO_CONTEXT_LENGTH": "2048", "ECHO_MODEL_PATH": str(library)}
        for model, flags, expected in (("qwen3-1.7b-npu", [], 2048),
                                       ("fixture:1", ["--default-context", "1024"], 1024),
                                       (None, [], 2048)):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            case_env = env
            if flags:
                case_env = {**env, "ECHO_MODEL_PATH": "invalid-relative-path"}
                flags = [*flags, "--model-path", str(root)]
            args = [executable, "serve", *([model] if model else []), "--port", str(port), *flags]
            with subprocess.Popen(args, cwd=cwd, env=case_env, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as server:
                try:
                    deadline = time.monotonic() + 5
                    while True:
                        self.assertIsNone(server.poll(), "Native startup exited before readiness")
                        client = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                        try:
                            client.request("GET", "/v1/models")
                            response = client.getresponse()
                            self.assertEqual(response.status, 200)
                            models = {item["id"]: item for item in json.loads(response.read())["data"]}
                            self.assertEqual(models["qwen3-1.7b-npu"]["context_capacity"]["default"], expected)
                            if model is None:
                                body = json.dumps({"messages": [{"role": "user", "content": "hello"}]})
                                client.request("POST", "/v1/chat/completions", body,
                                               {"Content-Type": "application/json"})
                                response = client.getresponse()
                                self.assertEqual(response.status, 200)
                                self.assertEqual(json.loads(response.read())["model"], default_model)
                            break
                        except (ConnectionRefusedError, TimeoutError):
                            if time.monotonic() >= deadline:
                                self.fail("Native startup did not become ready")
                            time.sleep(0.05)
                        finally:
                            client.close()
                finally:
                    server.kill()
                    server.wait(timeout=5)

    def test_auto_uses_selected_model_default_after_switches(self):
        for model, default in (("qwen3-1.7b-npu", 4096), ("qwen3-4b-npu", 8192),
                               ("qwen3-1.7b-npu", 4096)):
            response = self.submit(model=model, num_ctx=16383, max_tokens=9000).getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            for prompt, status in ((default - 32, 200), (default - 31, 400)):
                response = self.submit(f"prompt-tokens:{prompt}", model=model).getresponse()
                self.assertEqual(response.status, status)
                response.read()
        self.answer()

    def test_catalog_and_response_model_identity(self):
        client = self.connect()
        client.request("GET", "/v1/models")
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        ids = [m["id"] for m in json.loads(response.read())["data"]]
        self.assertCountEqual(ids, ["qwen3-4b-npu", "qwen3-1.7b-npu", "lfm3-1.7b-npu",
                                    "lfm2.5-1.2b-npu", "minicpm5-2b-npu", "unsupported"])
        for model in ("qwen3-1.7b-npu", "lfm3-1.7b-npu", "qwen3-4b-npu"):
            for stream in (False, True):
                response = self.submit(model=model, stream=stream,
                    chat_template_kwargs={"enable_thinking": True}).getresponse()
                self.assertEqual(response.status, 200)
                payload = response.read().decode()
                if stream:
                    chunks = [json.loads(line[6:]) for line in payload.splitlines()
                              if line.startswith("data: ") and line != "data: [DONE]"]
                    self.assertTrue(chunks)
                    self.assertTrue(all(c["model"] == model for c in chunks))
                else:
                    self.assertEqual(json.loads(payload)["model"], model)

    def test_lfm3_tool_round_trip(self):
        model = "lfm3-1.7b-npu"
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"key": {"type": "string"},
                                             "count": {"type": "integer"}}}}}]
        response = self.submit(command="lfm3-tool", model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        choice = json.loads(response.read())["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"key": "001", "count": 2})

        response = self.submit(command="lfm3-tool", stream=True, model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        lines = response.read().decode().splitlines()
        chunks = [json.loads(line[6:])["choices"][0] for line in lines
                  if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertIn("data: [DONE]", lines)
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        stream_call = next(chunk["delta"]["tool_calls"][0] for chunk in chunks if
                           "tool_calls" in chunk["delta"])
        self.assertEqual(stream_call["function"], call["function"])

        messages = [{"role": "user", "content": "lfm3-tool"}, choice["message"],
                    {"role": "tool", "tool_call_id": call["id"], "content": "lfm3-tool-result"}]
        response = self.submit(model=model, messages=messages, tools=tools,
                               tool_choice="none").getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "lfm3-tool-result")
        call["function"]["arguments"] = "[]"
        response = self.submit(model=model, messages=messages).getresponse()
        self.assertEqual(response.status, 400)
        self.assertIn("must be a JSON object", json.loads(response.read())["error"]["message"])

    def test_minicpm5_tool_round_trip(self):
        model = "minicpm5-2b-npu"
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"key": {"type": "string"},
                                             "count": {"type": "integer"}}}}}]
        response = self.submit("minicpm5-tool", model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        choice = json.loads(response.read())["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Checking.")
        calls = choice["message"]["tool_calls"]
        self.assertEqual([call["id"] for call in calls], ["call_0", "call_1"])
        self.assertEqual([json.loads(call["function"]["arguments"]) for call in calls],
                         [{"key": "</function></param>&\n001", "count": 2}, {"key": "002"}])

        response = self.submit("minicpm5-tool", stream=True, model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        events = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event)["choices"][0] for event in events[:-1]]
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        self.assertEqual([call for chunk in chunks for call in chunk["delta"].get("tool_calls", [])],
                         [dict(call, index=index) for index, call in enumerate(calls)])

        messages = [{"role": "user", "content": "minicpm5-tool"}, choice["message"],
                    *[{"role": "tool", "tool_call_id": call["id"], "content": "minicpm5-tool-result"}
                      for call in calls]]
        response = self.submit(model=model, messages=messages, tools=tools, tool_choice="none").getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"],
                         "minicpm5-tool-result")
        response = self.submit("minicpm5-invalid-tool", model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 503)
        self.assertIn("error", json.loads(response.read()))

    def test_lfm25_tool_round_trip(self):
        model = "lfm2.5-1.2b-npu"
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"key": {"type": "string"},
                                             "filters": {"type": "object"}}}}}]
        response = self.submit(command="lfm25-tool", model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        choice = json.loads(response.read())["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        calls = choice["message"]["tool_calls"]
        self.assertEqual([call["id"] for call in calls], ["call_0", "call_1"])
        self.assertEqual([call["function"]["name"] for call in calls], ["lookup", "lookup"])
        self.assertEqual([json.loads(call["function"]["arguments"]) for call in calls],
                         [{"key": "O'Brien, 001", "filters": {"values": [2, True, None]}},
                          {"key": "002"}])

        response = self.submit(command="lfm25-tool", stream=True, model=model, tools=tools).getresponse()
        self.assertEqual(response.status, 200)
        lines = response.read().decode().splitlines()
        self.assertIn("data: [DONE]", lines)
        chunks = [json.loads(line[6:])["choices"][0] for line in lines
                  if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        streamed = [call for chunk in chunks for call in chunk["delta"].get("tool_calls", [])]
        self.assertEqual(streamed, [dict(call, index=index) for index, call in enumerate(calls)])

        messages = [{"role": "user", "content": "lfm25-tool"}, choice["message"],
                    *[{"role": "tool", "tool_call_id": call["id"], "content": "lfm25-tool-result"}
                      for call in calls]]
        response = self.submit(model=model, messages=messages, tools=tools, tool_choice="none").getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"],
                         "lfm25-tool-result")
        calls[0]["function"]["arguments"] = "[]"
        response = self.submit(model=model, messages=messages).getresponse()
        self.assertEqual(response.status, 400)
        self.assertIn("must be a JSON object", json.loads(response.read())["error"]["message"])

    def test_lfm25_rejects_invalid_generated_tools(self):
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        for command in ("lfm25-invalid-tool", "lfm25-unknown-tool"):
            with self.subTest(command=command):
                response = self.submit(command=command, model="lfm2.5-1.2b-npu", tools=tools).getresponse()
                self.assertEqual(response.status, 503)
                self.assertNotIn("tool_calls", json.loads(response.read()))
        self.answer()

    def test_unknown_model_rejected_without_switch(self):
        response = self.submit(model="not-registered").getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        self.answer()

    def test_native_thinking_requirement_rejected_before_loading(self):
        for kwargs in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
            response = self.submit(model="lfm3-1.7b-npu", **kwargs).getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("requires native thinking", json.loads(response.read())["error"]["message"])
        self.answer()

    def test_native_template_default_and_explicit_off_are_independent(self):
        for kwargs, expected_reasoning in (({}, True),
                ({"chat_template_kwargs": {"enable_thinking": False}}, False),
                ({"chat_template_kwargs": {"enable_thinking": True}}, True),
                ({}, True)):
            response = self.submit(command="template-default-thinking", **kwargs).getresponse()
            self.assertEqual(response.status, 200)
            message = json.loads(response.read())["choices"][0]["message"]
            self.assertEqual(message["content"], "answer")
            self.assertEqual(bool(message.get("reasoning_content")), expected_reasoning)

    def test_load_failure_does_not_substitute_or_disable_other_models(self):
        for model in ("unsupported", "unsupported", "qwen3-1.7b-npu", "qwen3-4b-npu"):
            response = self.submit(model=model).getresponse()
            self.assertEqual(response.status, 503 if model == "unsupported" else 200)
            payload = json.loads(response.read())
            if model == "unsupported":
                self.assertIn("No fallback", payload["error"]["message"])
            else:
                self.assertEqual(payload["model"], model)
        self.wait_event("loading model unsupported")
        self.wait_event("model load failed unsupported")
        self.wait_event("loading model qwen3-1.7b-npu")
        self.assertEqual(sum("loading model unsupported" in line for line in self.log), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)