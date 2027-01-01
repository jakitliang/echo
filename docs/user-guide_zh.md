# Echo 用户手册

[English](./user-guide.md) | 简体中文

## 安装

运行推理需要 Windows x64、受支持的 Intel NPU 和已安装的驱动。将整个 Windows ZIP 解压到任意目录。不要单独移动 `bin` 里的 `elm.exe`：它会从同一目录读取模型清单和运行库 DLL。无需安装器、单独安装 OpenVINO SDK 或修改全局 `PATH`。

如需查看程序版本，在解压目录运行 `.\bin\elm.exe --version`，或右键单击 `elm.exe` 并打开 **属性 → 详细信息**。

## 模型库

用 `list` 查看清单中的模型及其本地状态：

```powershell
.\bin\elm.exe list
.\bin\elm.exe list --filter installed
.\bin\elm.exe list --filter not-installed --json
```

默认筛选条件为 `all`。列表同时显示 `pull` 用的标签和 `serve` 用的模型 ID。`installed` 表示所需文件齐全；如果本地路径已存在但缺文件或不是目录，则显示 `incomplete`，也会出现在 `not-installed` 筛选结果中。列表命令不校验哈希、不联网，也不启动推理。

ZIP 不含模型权重。在 Windows 上，`pull` 从 Hugging Face 下载固定公开版本，校验文件后再安装。下载不需要 Hugging Face 账号、Git、Python 或 NPU。

```powershell
.\bin\elm.exe pull lfm2.5:1.2b --dry-run
.\bin\elm.exe pull lfm2.5:1.2b
.\bin\elm.exe serve lfm2.5:1.2b
```

`--dry-run` 不联网、不写文件，只显示目标目录和预计下载量上限。下载中断后，重新运行同一命令即可尝试续传。`pull` 不会覆盖校验不匹配的已有目录。手动安装时，请使用匹配的 OpenVINO 导出，并保留完整的原始文件。

`check` 会离线报告缺失文件、大小不符和哈希不符；校验失败时返回非零退出码。要修复固定版本的模型，请先停止 Echo 服务，再运行：

```powershell
.\bin\elm.exe check lfm2.5:1.2b
.\bin\elm.exe pull lfm2.5:1.2b --repair --dry-run
.\bin\elm.exe pull lfm2.5:1.2b --repair --quiet
```

修复会先暂存并校验所有需要替换的文件，再逐个替换；正确文件和无关文件保持不动。`--quiet` 隐藏下载进度，但保留结果、错误和预览计划。

默认模型库是 `%USERPROFILE%\.elm`，每个模型放在 `models` 下的独立目录：

```text
%USERPROFILE%\.elm\
  models\
    lfm2.5-1.2b-npu\
      config.json
      generation_config.json
      openvino_model.xml
      openvino_model.bin
      ... 其余导出文件 ...
```

| 模型标签 | 模型 ID | 说明 |
| --- | --- | --- |
| [`qwen3:4b`](https://huggingface.co/jakitliang/Echo-Qwen3-4B-NPU) | `qwen3-4b-npu` | 可切换思考模式，支持工具调用 |
| [`qwen3:1.7b`](https://huggingface.co/jakitliang/Echo-Qwen3-1.7B-NPU) | `qwen3-1.7b-npu` | 可切换思考模式，支持工具调用 |
| [`lfm2.5:1.2b`](https://huggingface.co/jakitliang/Echo-LFM2.5-1.2B-NPU) | `lfm2.5-1.2b-npu` | Instruct（默认模型）；支持工具调用，无思考模式 |
| [`lfm2.5:1.2b-thinking`](https://huggingface.co/jakitliang/Echo-LFM2.5-1.2B-Thinking-NPU/tree/42968b421b2b6e81620f7b77d5028787073a7356) | `lfm2.5-1.2b-thinking-npu` | 始终思考；支持工具调用 |
| [`lfm2.5:2.6b`](https://huggingface.co/jakitliang/Echo-LFM2.5-2.6B-NPU/tree/94f0cfe998eb078dffeb4fb518694573961b79ac) | `lfm2.5-2.6b-npu` | Echo OpenVINO INT4 导出；默认思考，可实验性跳过；支持工具调用 |
| [`minicpm5:2b`](https://huggingface.co/OpenVINO/MiniCPM5-2B-int4-gq-ov/tree/f609cd6cdc040f08fcc0860ec23897b7b6a9f495) | `minicpm5-2b-npu` | Intel OpenVINO 官方 INT4 GQ；可切换思考模式，支持工具调用 |

`pull` 也接受模型 ID。各模型的许可条款见上表链接的模型仓库。

清单中 Qwen3 和 LFM2.5 的默认上下文为 8K token，MiniCPM5 为 4K。这些是默认值，不是上限；在模型有效容量允许时，可用 `num_ctx` 为单次请求选择更大的窗口。

随包的 `bin\model_list.json` 列出了每个模型所需的文件。没有对应目录的模型不会出现在列表里；如果目录已存在但文件不全，启动时会报错。

编译缓存保存在模型库的 `cache\openvino` 下。建议将模型库放在程序目录之外，更新程序时便不必移动模型和缓存。

## 环境变量

以下变量都是可选的，Echo 在启动时读取：

| 变量 | 用途 | 未设置时 |
| --- | --- | --- |
| `ECHO_MODEL_PATH` | 模型库根目录。填 `models` **上一级目录**的绝对路径，不要填到 `models` 或单个模型目录。 | 使用 `%USERPROFILE%\.elm`。 |
| `ECHO_CONTEXT_LENGTH` | 默认上下文 token 配额，须为正整数，包含输入和最大输出，并受模型有效容量限制。 | 使用模型清单里的 `default_context_length`。 |

`list`、`pull`、`check` 和 `serve` 都可以用 `--model-path DIR` 临时指定模型库，其优先级高于 `ECHO_MODEL_PATH`。请传入模型库根目录的绝对路径，而不是单个模型目录。这个参数不改变清单的查找位置。

仅对当前 PowerShell 和从它启动的 Echo 生效：

```powershell
$env:ECHO_MODEL_PATH = 'D:\ModelLibrary'
$env:ECHO_CONTEXT_LENGTH = '16384'
```

此例中，默认模型应放在 `D:\ModelLibrary\models\lfm2.5-1.2b-npu`。

如果希望以后打开的终端也使用这些设置，可以保存为 Windows 当前用户的环境变量，无需管理员权限：

```powershell
[Environment]::SetEnvironmentVariable('ECHO_MODEL_PATH', 'D:\ModelLibrary', 'User')
[Environment]::SetEnvironmentVariable('ECHO_CONTEXT_LENGTH', '16384', 'User')
```

保存后重新打开终端，再启动 Echo；已经运行的服务不会自动更新。启动参数 `--default-context` 优先于 `ECHO_CONTEXT_LENGTH`，单次请求仍可用 `num_ctx` 指定自己的配额。

## 在终端聊天

```powershell
.\bin\elm.exe run lfm2.5:1.2b
```

`run` 接受已安装模型的标签或 ID，流式输出回复，在内存中保留当前对话，不监听 HTTP 端口。支持 `--model-path` 和 `--default-context`。模型还没安装时，先用 `elm pull` 下载。

输入 `/?` 查看帮助，`/clear` 清空对话但保留已加载模型，`/bye`（也可用 `/exit` 或 EOF）退出。生成时按 `Ctrl+C` 可取消当前回复，被取消的这一轮不会加入对话历史。

## 启动服务

用 `elm pull lfm2.5:1.2b` 安装默认模型后，在解压目录运行：

```powershell
.\bin\elm.exe serve
```

如需指定另一个已安装的启动模型和端口：

```powershell
.\bin\elm.exe serve qwen3-1.7b-npu --port 18081
```

服务默认监听 `127.0.0.1:18080`。首次加载时，OpenVINO 可能需要花一些时间编译模型。使用期间保持服务窗口开启，按 **Ctrl+C** 停止。

## 连接客户端

在 Chatbox 等 OpenAI 兼容客户端中，将 API 地址设为 `http://127.0.0.1:18080/v1`，并选择一个已安装的模型 ID。如果改过端口，地址也要一同修改。Echo 不要求或校验 API 密钥，也不对其他网络接口开放。

默认不允许网页跨域读取响应。若要让网页访问 Echo，请指定网页的完整来源（协议、主机和端口，不含路径）：

```powershell
.\bin\elm.exe serve --cors-origins 'http://localhost:3000'
```

多个来源用逗号分隔，不加空格。`--cors-origins '*'` 允许任意网站读取响应，前提是浏览器允许连接。Echo 不验证请求身份，建议只放行明确的来源。此选项不会改变仅监听本机的限制。

也可以直接用 PowerShell 列出模型、发送一条测试消息：

```powershell
Invoke-RestMethod 'http://127.0.0.1:18080/v1/models'

$body = @{
    model = 'lfm2.5-1.2b-npu'
    messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' })
    max_tokens = 256
} | ConvertTo-Json -Depth 5

Invoke-RestMethod 'http://127.0.0.1:18080/v1/chat/completions' `
    -Method Post -ContentType 'application/json' -Body $body
```

设置 `stream: true` 可以接收 SSE 流式响应。支持思考切换的模型可以用 `chat_template_kwargs.enable_thinking` 控制思考模式。工具定义和 `tool_choice` 只对当前请求生效。

LFM2.5-2.6B 在省略此选项或设为 `true` 时保留原生思考。设为 `false` 时，Echo 会预填空的思考块，而不是隐藏已生成的思考。原模型没有原生关闭开关；跳过思考属于实验功能，可能降低回答质量。

## 上下文长度

`num_ctx` 是单次请求的 token 配额，包含完整提示和最大输出（`max_tokens`）。不传则使用默认窗口；显式设置时，必须是模型支持范围内的正整数。如果请求超出配额，服务会返回 HTTP 400，不会截断提示。

如果 `max_tokens` 和 `max_completion_tokens` 都没传，EchoLM 最多生成 4096 tokens；剩余上下文不足时按剩余空间计算。思考和正文共用这份预算。显式设置输出上限可覆盖此默认值。

默认窗口的配置方式见[环境变量](#环境变量)。切换模型或上下文窗口可能需要重新加载推理 pipeline；如果没有缓存，还会触发编译。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到模型或缺少文件 | 检查 `ECHO_MODEL_PATH`、目录名和 `bin\model_list.json` 中的必需文件清单。 |
| NPU 启动失败 | 检查 Intel NPU 驱动，关闭其他正在运行的 Echo 实例后再试。Echo 不会回退到 CPU 或 GPU。 |
| 客户端连接失败 | 确认服务仍在运行、端口正确。`GET /health` 可查看后端是否就绪。 |
| 长请求返回 HTTP 400 | 缩短对话或降低 `max_tokens`；需要时选择更大且受支持的 `num_ctx`。 |
| 队列满时返回 HTTP 503 | 等待已有请求完成后重试。 |

取消推理或退出服务时，需要等 NPU 调用交还控制权，可能不会立刻生效。
