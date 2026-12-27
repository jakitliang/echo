# Echo：在 Intel NPU 上运行本地聊天模型

> 算力在芯，片云不沾

<img src="./docs/Echo.png" alt="Echo 标志" width="160">

[English](./README.md) | 简体中文

Echo 使用 [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) 在 Intel NPU 上运行语言模型，提供 OpenAI 兼容的聊天 API，可接入 Chatbox 等客户端。

## 特点

- Windows x64 便携 ZIP，无需安装器或单独安装 SDK。
- 本地推理，无需云端账户或 API 密钥。服务只监听本机。
- 支持流式聊天；推理内容和工具调用取决于所选模型。
- 模型库与程序分开，更新程序不用重新部署模型。

## 使用

从 [GitHub Releases](https://github.com/jakitliang/echo/releases) 下载 `EchoLM-win-x64.zip`。推送 `v*` 标签（例如 `v0.1.0`）时，GitHub Actions 会自动构建并发布 ZIP。构建不下载模型，也不运行 NPU 硬件测试。

在已安装 Intel NPU 驱动的 Windows x64 电脑上解压 ZIP。在解压目录中运行以下命令，将默认模型下载到[模型库](./docs/user-guide_zh.md#模型库)，再启动服务：

```powershell
.\bin\elm.exe pull lfm2.5:1.2b
.\bin\elm.exe serve
```

将聊天客户端的 API 地址设为 `http://127.0.0.1:18080/v1`，选择默认模型 `lfm2.5-1.2b-npu`。启动服务不会自动下载模型。

安装步骤、模型 ID、API 示例和常见问题见[用户手册](./docs/user-guide_zh.md)。

Windows 真机验证先执行 `elm pull lfm3:1.7b` 和 `elm serve lfm3:1.7b`。冒烟请求显式关闭思考，不影响服务默认行为或其他请求。[test-live.ps1](./scripts/test-live.ps1) 验证运行库，加 `-VerifyThinking` 才测关 → 开 → 关。[test-protocol-live.ps1](./scripts/test-protocol-live.ps1) 验证 SSE、历史消息、工具调用，以及客户端回传工具结果后的续答。[test-disconnect-live.ps1](./scripts/test-disconnect-live.ps1) 验证首包前断线和恢复。[test-device-live.py](./scripts/test-device-live.py) 单独观测解码中断后 NPU 是否空闲；`--abort-phase prefill` 可切换为首包前探针。

自定义模型清单可通过 `chat_codec` 为 HTTP 和终端选择同一套聊天适配。省略时沿用默认 JSON codec；使用 LFM3 原生模板时设为 `lfm3`。思考和工具支持仍由清单单独声明。

## 许可证

[BSD 2-Clause](./LICENSE)。随包分发的第三方组件保留各自的许可证。
