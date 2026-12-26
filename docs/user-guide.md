# Echo User Guide

English | [简体中文](./user-guide_zh.md)

## Install

You need Windows x64, a supported Intel NPU, and its driver. Extract the entire Windows ZIP to a folder of your choice. Do not move `echo_server.exe` out of `bin`: it looks for `model_list.json` and the runtime DLLs next to the executable. No installer, separate OpenVINO SDK, or global `PATH` change is required.

To check the application version, right-click `echo_server.exe` and open **Properties → Details**.

## Model library

The ZIP does not include model weights. Obtain a matching OpenVINO export and keep all its original model and tokenizer files together. The default library is `%USERPROFILE%\.elm`, with one directory per model under `models`:

```text
%USERPROFILE%\.elm\
  models\
    qwen3-4b-npu\
      config.json
      generation_config.json
      openvino_model.xml
      openvino_model.bin
      ... remaining export files ...
```

| Model ID | Model | Notes |
| --- | --- | --- |
| `qwen3-4b-npu` | Qwen3-4B | Default; thinking can be toggled; supports tool calls |
| `qwen3-1.7b-npu` | Qwen3-1.7B | Thinking can be toggled; supports tool calls |
| `lfm2.5-1.2b-npu` | LFM2.5-1.2B | No thinking toggle or tool calls |

See `bin\model_list.json` in the ZIP for the full list of required files. Models that have no directory are not listed; if a model directory exists but is incomplete, startup reports the missing files.

Echo stores its compilation cache under `cache\openvino` in the model library. Keep the library outside the application folder so you can update the program without moving models or caches.

## Environment variables

Both variables are optional. Echo reads them at startup.

| Variable | Purpose | If unset |
| --- | --- | --- |
| `ECHO_MODEL_PATH` | Absolute path to the model library root. Use the directory **above** `models`, not `models` itself or an individual model directory. | Uses `%USERPROFILE%\.elm`. |
| `ECHO_CONTEXT_LENGTH` | Default context budget in tokens, covering input plus maximum output. Use a positive integer; the model's effective capacity still applies. | Uses the model's `default_context_length` in the catalog. |

To set these for the current PowerShell session and any Echo instance started from it:

```powershell
$env:ECHO_MODEL_PATH = 'D:\ModelLibrary'
$env:ECHO_CONTEXT_LENGTH = '16384'
```

In this example, the default model belongs in `D:\ModelLibrary\models\qwen3-4b-npu`.

To keep these settings for future sessions, save them as Windows user environment variables. Administrator access is not required:

```powershell
[Environment]::SetEnvironmentVariable('ECHO_MODEL_PATH', 'D:\ModelLibrary', 'User')
[Environment]::SetEnvironmentVariable('ECHO_CONTEXT_LENGTH', '16384', 'User')
```

After saving, open a new terminal and start Echo again. A running server does not pick up changes automatically. The startup flag `--default-context` takes precedence over `ECHO_CONTEXT_LENGTH`; individual requests can still set their own budget with `num_ctx`.

## Start the server

From the extracted ZIP directory, run:

```powershell
.\bin\echo_server.exe serve
```

To choose a different installed startup model and port:

```powershell
.\bin\echo_server.exe serve qwen3-1.7b-npu --port 18081
```

Echo listens on `127.0.0.1:18080` by default. The first load can take longer while OpenVINO compiles the model. Leave the server terminal open; press **Ctrl+C** to stop it.

## Connect a client

In Chatbox or another OpenAI-compatible client, set the API base URL to `http://127.0.0.1:18080/v1` and select an installed model ID. If you changed the port, update the URL. Echo does not require or validate an API key. It does not listen on other network interfaces.

To list models or send a test message directly from PowerShell:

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

Set `stream: true` to receive server-sent events. On models that support it, `chat_template_kwargs.enable_thinking` controls thinking. Tool definitions and `tool_choice` apply to the current request only.

## Context length

`num_ctx` sets the per-request token budget for the full prompt plus the maximum output (`max_tokens`). Leave it out to use the default. If you set it, use a positive integer within that model's supported range. Requests that do not fit return HTTP 400 instead of truncating the prompt.

See [Environment variables](#environment-variables) for how to configure the default window. Changing the model or context window can load a different pipeline and may trigger compilation if there is no cached plan.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Model not found or required files missing | Check `ECHO_MODEL_PATH`, the directory name, and the required files in `bin\model_list.json`. |
| NPU startup error | Check the Intel NPU driver, then stop any other Echo service or probe and try again. Echo does not fall back to CPU or GPU. |
| Client cannot connect | Check that the server is running and the port matches. `GET /health` reports whether the backend is ready. |
| HTTP 400 for a long request | Shorten the conversation or lower `max_tokens`. If needed, choose a larger supported `num_ctx`. |
| HTTP 503 with a full queue | Let pending requests finish, then retry. |

Cancellation and shutdown wait for the NPU call to reach a point where it can return control. They may not take effect immediately.
