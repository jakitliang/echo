# Echo 用户手册

[English](./user-guide.md) | 简体中文

## 安装

需要 Windows x64、受支持的 Intel NPU 和已安装的驱动。将整个 Windows ZIP 解压到任意目录。不要单独移动 `bin` 里的 `echo_server.exe`：它会从同一目录读取 `model_list.json` 和运行库 DLL。无需安装器、单独安装 OpenVINO SDK 或修改全局 `PATH`。

如需查看程序版本，右键单击 `echo_server.exe`，打开 **属性 → 详细信息**。

## 模型库

ZIP 不含模型权重。请准备匹配的 OpenVINO 导出，保留完整的原始模型和分词器文件。默认模型库是 `%USERPROFILE%\.elm`，每个模型放在 `models` 下的独立目录：

```text
%USERPROFILE%\.elm\
  models\
    qwen3-4b-npu\
      config.json
      generation_config.json
      openvino_model.xml
      openvino_model.bin
      ... 其余导出文件 ...
```

| 模型 ID | 模型 | 说明 |
| --- | --- | --- |
| `qwen3-4b-npu` | Qwen3-4B | 默认模型；可切换思考模式，支持工具调用 |
| `qwen3-1.7b-npu` | Qwen3-1.7B | 可切换思考模式，支持工具调用 |
| `lfm2.5-1.2b-npu` | LFM2.5-1.2B | 不支持切换思考模式或工具调用 |

随包的 `bin\model_list.json` 列出了每个模型所需的文件。没有对应目录的模型不会出现在列表里；如果目录已存在但文件不全，启动时会报错。

编译缓存保存在模型库的 `cache\openvino` 下。建议将模型库放在程序目录之外，更新程序时便不必移动模型和缓存。

## 环境变量

以下变量都是可选的，Echo 在启动时读取：

| 变量 | 用途 | 未设置时 |
| --- | --- | --- |
| `ECHO_MODEL_PATH` | 模型库根目录。填 `models` **上一级目录**的绝对路径，不要填到 `models` 或单个模型目录。 | 使用 `%USERPROFILE%\.elm`。 |
| `ECHO_CONTEXT_LENGTH` | 默认上下文 token 配额，须为正整数，包含输入和最大输出，并受模型有效容量限制。 | 使用模型清单里的 `default_context_length`。 |

仅对当前 PowerShell 和从它启动的 Echo 生效：

```powershell
$env:ECHO_MODEL_PATH = 'D:\ModelLibrary'
$env:ECHO_CONTEXT_LENGTH = '16384'
```

此例中，默认模型应放在 `D:\ModelLibrary\models\qwen3-4b-npu`。

如果希望以后打开的终端也使用这些设置，可以保存为 Windows 当前用户的环境变量，无需管理员权限：

```powershell
[Environment]::SetEnvironmentVariable('ECHO_MODEL_PATH', 'D:\ModelLibrary', 'User')
[Environment]::SetEnvironmentVariable('ECHO_CONTEXT_LENGTH', '16384', 'User')
```

保存后重新打开终端，再启动 Echo；已经运行的服务不会自动更新。启动参数 `--default-context` 优先于 `ECHO_CONTEXT_LENGTH`，单次请求仍可用 `num_ctx` 指定自己的配额。

## 启动服务

在解压目录运行：

```powershell
.\bin\echo_server.exe serve
```

如需指定另一个已安装的启动模型和端口：

```powershell
.\bin\echo_server.exe serve qwen3-1.7b-npu --port 18081
```

服务默认监听 `127.0.0.1:18080`。首次加载时，OpenVINO 可能需要花一些时间编译模型。使用期间保持服务窗口开启，按 **Ctrl+C** 停止。

## 连接客户端

在 Chatbox 等 OpenAI 兼容客户端中，将 API 地址设为 `http://127.0.0.1:18080/v1`，并选择一个已安装的模型 ID。如果改过端口，地址也要一同修改。Echo 不要求或校验 API 密钥，也不对其他网络接口开放。

也可以直接用 PowerShell 列出模型、发送一条测试消息：

```powershell
Invoke-RestMethod 'http://127.0.0.1:18080/v1/models'

$body = @{
    model = 'qwen3-4b-npu'
    messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' })
    max_tokens = 256
} | ConvertTo-Json -Depth 5

Invoke-RestMethod 'http://127.0.0.1:18080/v1/chat/completions' `
    -Method Post -ContentType 'application/json' -Body $body
```

设置 `stream: true` 可以接收 SSE 流式响应。支持思考切换的模型可以用 `chat_template_kwargs.enable_thinking` 控制思考模式。工具定义和 `tool_choice` 只对当前请求生效。

## 上下文长度

`num_ctx` 是单次请求的 token 配额，包含完整提示和最大输出（`max_tokens`）。不传则使用默认窗口；显式设置时，必须是模型支持范围内的正整数。如果请求超出配额，服务会返回 HTTP 400，不会截断提示。

默认窗口的配置方式见[环境变量](#环境变量)。切换模型或上下文窗口可能需要重新加载推理 pipeline；如果没有缓存，还会触发编译。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到模型或缺少文件 | 检查 `ECHO_MODEL_PATH`、目录名和 `bin\model_list.json` 中的必需文件清单。 |
| NPU 启动失败 | 检查 Intel NPU 驱动，关闭其他 Echo 服务或探测程序后再试。Echo 不会回退到 CPU 或 GPU。 |
| 客户端连接失败 | 确认服务仍在运行、端口正确。`GET /health` 可查看后端是否就绪。 |
| 长请求返回 HTTP 400 | 缩短对话或降低 `max_tokens`；需要时选择更大且受支持的 `num_ctx`。 |
| 队列满时返回 HTTP 503 | 等待已有请求完成后重试。 |

取消推理或退出服务时，需要等 NPU 调用交还控制权，可能不会立刻生效。
