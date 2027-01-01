# Echo User Guide

English | [简体中文](./user-guide_zh.md)

## Install

You need Windows x64, a supported Intel NPU, and its driver to run inference. Extract the entire Windows ZIP to a folder of your choice. Do not move `elm.exe` out of `bin`: it looks for the model manifests and runtime DLLs next to the executable. No installer, separate OpenVINO SDK, or global `PATH` change is required.

To check the application version, run `.\bin\elm.exe --version` from the extracted folder or right-click `elm.exe` and open **Properties → Details**.

## Model library

Use `list` to see catalog models and their local status:

```powershell
.\bin\elm.exe list
.\bin\elm.exe list --filter installed
.\bin\elm.exe list --filter not-installed --json
```

The default filter is `all`. `list` shows the pull tag and the model ID used by `serve`. `installed` means all required files are present; `incomplete` means an entry exists locally but is missing required files or is not a directory. `not-installed` filtering includes incomplete installations. The command does not verify hashes, contact the network, or start inference.

The ZIP does not include weights. On Windows, `pull` downloads a fixed public Hugging Face revision and verifies its files before installing it. You do not need a Hugging Face account, Git, Python, or an NPU to download a model.

```powershell
.\bin\elm.exe pull lfm2.5:1.2b --dry-run
.\bin\elm.exe pull lfm2.5:1.2b
.\bin\elm.exe serve lfm2.5:1.2b
```

`--dry-run` shows the destination and maximum download size without writing files or contacting the network. If a download is interrupted, rerun the same command to resume where supported. `pull` does not overwrite an existing directory that fails verification. For manually installed models, keep all original files from a matching OpenVINO export together.

Use `check` to report missing files, size mismatches and hash mismatches offline. It returns a nonzero exit code if verification fails. To repair a pinned model, stop Echo first and run:

```powershell
.\bin\elm.exe check lfm2.5:1.2b
.\bin\elm.exe pull lfm2.5:1.2b --repair --dry-run
.\bin\elm.exe pull lfm2.5:1.2b --repair --quiet
```

Repair stages and verifies all needed replacements before applying them file by file. It leaves valid files and unrelated files in place. `--quiet` hides download progress but keeps the result, errors, and any dry-run plan.

The default library is `%USERPROFILE%\.elm`, with one directory per model under `models`:

```text
%USERPROFILE%\.elm\
  models\
    lfm2.5-1.2b-npu\
      config.json
      generation_config.json
      openvino_model.xml
      openvino_model.bin
      ... remaining export files ...
```

| Model tag | Model ID | Notes |
| --- | --- | --- |
| [`qwen3:4b`](https://huggingface.co/jakitliang/Echo-Qwen3-4B-NPU) | `qwen3-4b-npu` | Thinking can be toggled; supports tool calls |
| [`qwen3:1.7b`](https://huggingface.co/jakitliang/Echo-Qwen3-1.7B-NPU) | `qwen3-1.7b-npu` | Thinking can be toggled; supports tool calls |
| [`lfm2.5:1.2b`](https://huggingface.co/jakitliang/Echo-LFM2.5-1.2B-NPU) | `lfm2.5-1.2b-npu` | Instruct (default); tool calling, no thinking mode |
| [`lfm2.5:1.2b-thinking`](https://huggingface.co/jakitliang/Echo-LFM2.5-1.2B-Thinking-NPU/tree/42968b421b2b6e81620f7b77d5028787073a7356) | `lfm2.5-1.2b-thinking-npu` | Always reasons; supports tool calls |
| [`lfm2.5:2.6b`](https://huggingface.co/jakitliang/Echo-LFM2.5-2.6B-NPU/tree/94f0cfe998eb078dffeb4fb518694573961b79ac) | `lfm2.5-2.6b-npu` | Echo OpenVINO INT4 export; thinking on by default, with experimental skip; supports tool calls |
| [`minicpm5:2b`](https://huggingface.co/OpenVINO/MiniCPM5-2B-int4-gq-ov/tree/f609cd6cdc040f08fcc0860ec23897b7b6a9f495) | `minicpm5-2b-npu` | Intel OpenVINO MiniCPM5 INT4 GQ; thinking can be toggled; supports tool calls |

`pull` also accepts the model ID. See the linked model repositories for the models' license terms.

The catalog defaults to 8K tokens for Qwen3 and LFM2.5 and 4K for MiniCPM5. These are defaults, not maximums: use `num_ctx` to request a larger window when the model's effective capacity allows it.

See `bin\model_list.json` in the ZIP for the full list of required files. Models that have no directory are not listed; if a model directory exists but is incomplete, startup reports the missing files.

Echo stores its compilation cache under `cache\openvino` in the model library. Keep the library outside the application folder so you can update the program without moving models or caches.

## Environment variables

Both variables are optional. Echo reads them at startup.

| Variable | Purpose | If unset |
| --- | --- | --- |
| `ECHO_MODEL_PATH` | Absolute path to the model library root. Use the directory **above** `models`, not `models` itself or an individual model directory. | Uses `%USERPROFILE%\.elm`. |
| `ECHO_CONTEXT_LENGTH` | Default context budget in tokens, covering input plus maximum output. Use a positive integer; the model's effective capacity still applies. | Uses the model's `default_context_length` in the catalog. |

For a single invocation, `--model-path DIR` takes priority over `ECHO_MODEL_PATH` for `list`, `pull`, `check`, and `serve`. Pass the absolute library root, not an individual model directory. This flag does not change where Echo reads the catalog.

To set these for the current PowerShell session and any Echo instance started from it:

```powershell
$env:ECHO_MODEL_PATH = 'D:\ModelLibrary'
$env:ECHO_CONTEXT_LENGTH = '16384'
```

In this example, the default model belongs in `D:\ModelLibrary\models\lfm2.5-1.2b-npu`.

To keep these settings for future sessions, save them as Windows user environment variables. Administrator access is not required:

```powershell
[Environment]::SetEnvironmentVariable('ECHO_MODEL_PATH', 'D:\ModelLibrary', 'User')
[Environment]::SetEnvironmentVariable('ECHO_CONTEXT_LENGTH', '16384', 'User')
```

After saving, open a new terminal and start Echo again. A running server does not pick up changes automatically. The startup flag `--default-context` takes precedence over `ECHO_CONTEXT_LENGTH`; individual requests can still set their own budget with `num_ctx`.

## Chat in the terminal

```powershell
.\bin\elm.exe run lfm2.5:1.2b
```

`run` accepts an installed model tag or ID. It streams replies and keeps the conversation in memory without opening an HTTP port. It accepts `--model-path` and `--default-context`. Install missing models with `elm pull` first.

Type `/?` for help, `/clear` to reset the conversation while keeping the model loaded, or `/bye` (also `/exit` or EOF) to quit. During generation, `Ctrl+C` cancels the current reply without adding that turn to the conversation.

## Start the server

From the extracted ZIP directory, run the following after installing the default model (`elm pull lfm2.5:1.2b`):

```powershell
.\bin\elm.exe serve
```

To choose a different installed startup model and port:

```powershell
.\bin\elm.exe serve qwen3-1.7b-npu --port 18081
```

Echo listens on `127.0.0.1:18080` by default. The first load can take longer while OpenVINO compiles the model. Leave the server terminal open; press **Ctrl+C** to stop it.

## Connect a client

In Chatbox or another OpenAI-compatible client, set the API base URL to `http://127.0.0.1:18080/v1` and select an installed model ID. If you changed the port, update the URL. Echo does not require or validate an API key. It does not listen on other network interfaces.

Cross-origin browser access is disabled by default. To allow a web app, pass its exact origin (scheme, host, and port, without a path):

```powershell
.\bin\elm.exe serve --cors-origins 'http://localhost:3000'
```

Separate multiple origins with commas and no spaces. `--cors-origins '*'` allows any website to read responses if the browser permits the connection. Prefer specific origins; Echo does not authenticate requests. This option does not change the loopback-only listen address.

To list models or send a test message directly from PowerShell:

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

Set `stream: true` to receive server-sent events. On models that support it, `chat_template_kwargs.enable_thinking` controls thinking. Tool definitions and `tool_choice` apply to the current request only.

LFM2.5-2.6B keeps its native reasoning when this option is omitted or `true`. When set to `false`, Echo prefills an empty thinking block rather than hiding generated reasoning. The original model has no native off switch; skipping is experimental and may reduce answer quality.

## Context length

`num_ctx` sets the per-request token budget for the full prompt plus the maximum output (`max_tokens`). Leave it out to use the default. If you set it, use a positive integer within that model's supported range. Requests that do not fit return HTTP 400 instead of truncating the prompt.

If neither `max_tokens` nor `max_completion_tokens` is set, EchoLM generates at most 4096 tokens, or fewer if less context remains. Thinking and reply text share this budget. Set an explicit output limit to override the default.

See [Environment variables](#environment-variables) for how to configure the default window. Changing the model or context window can load a different pipeline and may trigger compilation if there is no cached plan.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Model not found or required files missing | Check `ECHO_MODEL_PATH`, the directory name, and the required files in `bin\model_list.json`. |
| NPU startup error | Check the Intel NPU driver, then stop any other running instance of Echo and try again. Echo does not fall back to CPU or GPU. |
| Client cannot connect | Check that the server is running and the port matches. `GET /health` reports whether the backend is ready. |
| HTTP 400 for a long request | Shorten the conversation or lower `max_tokens`. If needed, choose a larger supported `num_ctx`. |
| HTTP 503 with a full queue | Let pending requests finish, then retry. |

Cancellation and shutdown wait for the NPU call to reach a point where it can return control. They may not take effect immediately.
