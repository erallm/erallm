# Connecting Clients to `erallm serve`

`erallm serve` exposes an OpenAI-compatible HTTP/SSE API on `http://127.0.0.1:8080/v1` with `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{id}`, `/health`, and `/v1/health`. It serves text-only requests with streaming (`stream: true`, `stream_options.include_usage`), tool definitions, and `reasoning_content` when thinking is enabled.

## 1. Start the local server

```bash
erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend metal --port 8080
# Linux NVIDIA CUDA:
# erallm serve Qwen4-35B-A3B-EraLLM-4.2bpw --backend cuda --port 8080
```

- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** the checkpoint directory name by default (`Qwen4-35B-A3B-EraLLM-4.2bpw`), or whatever you pass to `--served-model-name`. Query `GET /v1/models` to confirm.
- **API key:** local `erallm serve` has auth disabled by default (clients accept any placeholder string such as `"not-needed"`). To require credentials (accepting both `Authorization: Bearer <key>` and `x-api-key: <key>`), configure `--api-key`, `--api-key-file`, or `ERALLM_API_KEY`.
- **Context length:** CUDA defaults to `8192`; Metal defaults to `32768`. Pass `--max-model-len <N>` explicitly when coding agents need larger prompts (as VRAM or unified memory allows).
- **Structured outputs and `strict: true`:** `response_format` with `json_object` and non-strict `json_schema` applies syntactic JSON object masking. `response_format.json_schema.strict: true` returns HTTP 400 until full schema-constrained decoding lands in a future release; `tools[].function.strict: true` is accepted for SDK compatibility without grammar-level argument enforcement yet.
- **Request tracing & body limit:** every HTTP and SSE response includes an `X-Request-Id` header (echoing a validated client-supplied header up to 128 visible ASCII bytes, or generating `req_<24_hex>`), exposed via `Access-Control-Expose-Headers`. The request body cap defaults to 64 MiB and can be adjusted with `--max-body-bytes <N>`.

## 2. OpenAI Python SDK

Install: `pip install openai` (or `uv pip install openai`).

```python
import openai

client = openai.OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="not-needed",
)

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-EraLLM-4.2bpw",
    messages=[
        {"role": "user", "content": "Explain sliding-window trellis quantization in 3 sentences."}
    ],
    max_completion_tokens=256,
)
print(resp.choices[0].message.content)

# Streaming with usage summary
stream = client.chat.completions.create(
    model="Qwen4-35B-A3B-EraLLM-4.2bpw",
    messages=[{"role": "user", "content": "Write a Python function to reverse a list."}],
    max_completion_tokens=256,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

## 3. OpenAI Node / TypeScript SDK

Install: `npm install openai`.

```js
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "not-needed",
});

const response = await client.chat.completions.create({
  model: "Qwen4-35B-A3B-EraLLM-4.2bpw",
  messages: [{ role: "user", content: "Summarize Q4PLES1 in one paragraph." }],
  max_completion_tokens: 256,
});

console.log(response.choices[0].message.content);
```

## 4. Open WebUI

In **Admin Panel -> Settings -> Connections -> OpenAI API**:

- **URL:** `http://127.0.0.1:8080/v1` (if Open WebUI runs inside Docker, use `http://host.docker.internal:8080/v1`, pass `--allowed-host host.docker.internal` to `erallm serve` when bound to loopback, or place an authenticating reverse proxy in front; avoid binding unauthenticated `0.0.0.0` on untrusted networks)
- **Key:** `not-needed`

Open WebUI auto-discovers the served model ID from `GET /v1/models`.

## 5. Cline (VS Code)

Open Cline **Settings -> API Provider**:

- **API Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** `not-needed`
- **Model ID:** `Qwen4-35B-A3B-EraLLM-4.2bpw` (must match `/v1/models` or `--served-model-name`)

Cline sends large system prompts and workspace context. On CUDA, start `erallm serve` with a higher `--max-model-len` (for example `--max-model-len 16384` or `32768`, depending on available VRAM) so prompts do not exceed the default `8192` token window.

## 6. Continue (VS Code / JetBrains)

Add an OpenAI-compatible provider entry to `~/.continue/config.yaml`:

```yaml
models:
  - name: EraLLM Qwen4-35B-A3B (4.2bpw)
    provider: openai
    model: Qwen4-35B-A3B-EraLLM-4.2bpw
    apiBase: http://127.0.0.1:8080/v1
    apiKey: not-needed
    roles:
      - chat
      - edit
      - apply
```

## 7. Clients with extra requirements or roadmap endpoints

| Client | Current status | Notes |
|---|---|---|
| **Cursor** | Requires HTTPS tunnel + auth | Cursor routes custom OpenAI base URLs through Cursor's cloud backend rather than directly from `127.0.0.1`. To connect Cursor, place `erallm serve` behind a public HTTPS tunnel (such as Cloudflare Tunnel, Tailscale Funnel, or ngrok) with `--api-key` enabled and either pass `--allowed-host <tunnel-hostname>` or configure the proxy to rewrite `Host` to `127.0.0.1`. Never expose an unauthenticated `erallm serve` port to the public internet. |
| **Codex CLI** (`/v1/responses`) | On roadmap | `erallm serve` currently implements `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{id}`, `/health`, and `/v1/health`. Native OpenAI Responses API (`/v1/responses`) support is planned. |
| **Claude Code** (`/v1/messages`) | On roadmap | Native Anthropic Messages API (`/v1/messages` and `/v1/messages/count_tokens`) compatibility is planned. |
