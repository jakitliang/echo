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

Extract the ZIP on a Windows x64 PC with a supported Intel NPU and its driver installed. Add a compatible OpenVINO model export to your [model library](./docs/user-guide.md#model-library), then run this from the extracted folder:

```powershell
.\bin\echo_server.exe serve
```

Set your chat client's API base URL to `http://127.0.0.1:18080/v1` and select `qwen3-4b-npu`, the default model. Models are supplied separately and are not downloaded automatically.

See the [User Guide](./docs/user-guide.md) for setup, supported model IDs, API examples, and troubleshooting.

## License

[BSD 2-Clause](./LICENSE). Bundled third-party components retain their own licenses.
