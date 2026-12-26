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

在已安装 Intel NPU 驱动的 Windows x64 电脑上解压 ZIP。将兼容的 OpenVINO 模型导出文件放入[模型库](./docs/user-guide_zh.md#模型库)，然后在解压目录中运行：

```powershell
.\bin\echo_server.exe serve
```

将聊天客户端的 API 地址设为 `http://127.0.0.1:18080/v1`，选择默认模型 `qwen3-4b-npu`。模型需另行准备，Echo 不会自动下载。

安装步骤、模型 ID、API 示例和常见问题见[用户手册](./docs/user-guide_zh.md)。

## 许可证

[BSD 2-Clause](./LICENSE)。随包分发的第三方组件保留各自的许可证。
