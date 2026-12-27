# Echo: Local Chat on Intel NPUs

> NPU inside, Cloud outside.

<img src="./docs/Echo.png" alt="Echo logo" width="160">

English | [简体中文](./README_zh.md)

Echo runs language models on Intel NPUs with [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai). It provides an OpenAI-compatible chat API for clients such as Chatbox.

## Features

- Portable Windows x64 ZIP. No installer or separate SDK is needed.
- Local inference with no cloud account or API key. The server listens on loopback only.
- Streaming chat, plus reasoning and tool calling on supported models.
- A separate model library that stays in place when you replace the application.

## Usage

Download `EchoLM-win-x64.zip` from [GitHub Releases](https://github.com/jakitliang/echo/releases). GitHub Actions builds and publishes the ZIP when a `v*` tag (for example, `v0.1.0`) is pushed. The build does not download models or run NPU hardware tests.

Extract the ZIP on a Windows x64 PC with a supported Intel NPU and its driver installed. From the extracted folder, download the default model to your [model library](./docs/user-guide.md#model-library), then start the server:

```powershell
.\bin\elm.exe pull lfm2.5:1.2b
.\bin\elm.exe serve
```

Set your chat client's API base URL to `http://127.0.0.1:18080/v1` and select `lfm2.5-1.2b-npu`, the default model. Starting the server does not download models.

See the [User Guide](./docs/user-guide.md) for setup, supported model IDs, API examples, and troubleshooting.

For the live Windows checks, run `elm pull lfm3:1.7b` and `elm serve lfm3:1.7b`. The smoke requests explicitly disable thinking; this does not change the server default or other requests. [test-live.ps1](./scripts/test-live.ps1) checks the runtime; add `-VerifyThinking` to test off → on → off. [test-protocol-live.ps1](./scripts/test-protocol-live.ps1) checks SSE, history, tool calls and continuation after a client-supplied tool result. [test-disconnect-live.ps1](./scripts/test-disconnect-live.ps1) checks pre-response disconnect and recovery. [test-device-live.py](./scripts/test-device-live.py) separately measures NPU idle after interrupting decoding; `--abort-phase prefill` selects the pre-output probe.

For custom model catalogs, `chat_codec` selects the model's chat behavior for both HTTP and the terminal. Omit it for the default JSON codec, or set it to `lfm3` for the native LFM3 template. Thinking and tool support are still declared separately in the catalog.

## License

[BSD 2-Clause](./LICENSE). Bundled third-party components retain their own licenses.
