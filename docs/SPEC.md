# Unified System One Server: API and architecture spec (v0.1)

Status: draft, 2026-12-12.

## 1. Goal

One local HTTP endpoint on an Apple Silicon Mac that any app can call to get typed,
calibrated decisions from any of several "System One" decision models, chosen per
request by name. The models today each ship their own runtime (kev's own server,
laya's pip package, clef's custom loader, MLX scripts, GGUF files); the server hides
that behind one contract.

Non-goals for v0.1: text generation, training, multi-machine scaling, a UI.

## 2. Public contract

The public API is the TypeSafe **System One** API, because two of the target
models already implement it, so their clients (for example `typesafe_sdk`) work
unchanged:

- kev-4b's card: "It implements TypeSafe's public System One API (`POST /v1/systemone`)".
- Cloudflare/clef's card: "The Clef API is fully compatible with Jev and SystemOne."

The request and response shapes below mirror `kev/api.py` in
github.com/jaredpalmer/kev, which is the open reference implementation.

### 2.1 `POST /v1/systemone`

Request:

```json
{
  "model": "kev-4b",
  "state": "I was charged twice for order 1182. Please refund one.",
  "questions": {
    "team":   {"type": "choice", "instructions": "Which team?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries"}},
    "urgent": {"type": "noul", "instructions": "Reply needed today?"},
    "tone":   {"type": "score", "instructions": "How angry?",
               "criteria": ["calm", "annoyed", "furious"]}
  }
}
```

- `state`: string, object, array, number, boolean or null.
- `model`: a name from `GET /v1/models`. Optional; the configured default is used when omitted.
- `questions`: 1 or more named questions, each one of:
  - `noul`: yes/no. `criteria` optional, keys `"true"` / `"false"` with descriptions.
  - `choice`: `criteria` is an object of 1 to 255 named options with optional descriptions.
  - `score`: `criteria` is an ordered list of 1 to 255 level descriptions.

Response (200):

```json
{
  "model": "kev-4b",
  "answers": {
    "team":   {"type": "choice", "choice": "billing", "confidence": 0.91,
               "probabilities": {"billing": 0.955, "shipping": 0.045}},
    "urgent": {"type": "noul", "noul": 0.62},
    "tone":   {"type": "score", "score": 0.84, "confidence": 0.55,
               "legend": {"0": "calm", "1": "annoyed", "2": "furious"},
               "probabilities": {"0": 0.31, "1": 0.54, "2": 0.15}}
  },
  "usage": {"input_tokens": 123, "output_tokens": 9},
  "latency_ms": 41.2
}
```

Backends may add extra fields (for example laya's `abstain`, `prediction_set`,
`route`); the gateway passes them through untouched. Clients that do not know a
field must ignore it.

Response headers: `x-typesafe-request-id` (echoed if the client sent one,
generated otherwise) and `x-usos-backend` (the backend that answered).

Errors:

| Status | When |
|---|---|
| 401 | `USOS_API_KEY` is set and the `Authorization: Bearer` header is missing or wrong |
| 404 | `model` is not a configured name |
| 422 | the request does not validate, or the backend refused it (its message is passed on) |
| 502 | the backend returned something that is not a valid response |
| 503 | the backend could not be started or did not become ready in time |

### 2.2 `GET /v1/models`

Lists every configured model, whether or not it is loaded:

```json
{"models": [{"name": "kev-4b", "backend": "systemone_http", "status": "stopped",
             "description": "...", "license": "apache-2.0"}]}
```

`status` is one of `stopped`, `starting`, `ready`, `error`.

### 2.3 `GET /healthz`

`{"ok": true}` once the gateway is up. It does not load models.

## 3. Architecture

```
app ──HTTP──▶ gateway (FastAPI, one port, default 127.0.0.1:8700)
                 │  validate request, pick backend by `model`
                 ▼
             Backend interface: start() · ready() · decide(request) · stop() · info()
                 ├─ systemone_http   proxy to any System One server; optionally launches and
                 │                   supervises it as a child process (kev.serve, clef, ...)
                 ├─ mock             deterministic answers, for tests and client development
                 └─ (later) laya     in-process via the `laya` package
                    (later) mlx      in-process MLX/GGUF loaders for models with no server
```

Why a proxying gateway first: kev already serves `/v1/systemone` on Apple
Silicon through MLX, chosen automatically (kev-4b card, "How to use"). Wrapping a
model's own maintained server is less code and less drift than re-implementing
its loader. In-process backends are added only for models that have no server.

### 3.1 Configuration (`models.yaml`)

```yaml
server: {host: 127.0.0.1, port: 8700, default_model: kev-4b}
models:
  kev-4b:
    backend: systemone_http
    upstream_model: kev-latest          # the name the upstream server expects
    base_url: http://127.0.0.1:8008
    launch:                             # omit to use an already-running server
      command: ["uv", "run", "--extra", "serve", "python", "-m", "kev.serve",
                "--run", "jaredpalmer/kev-4b", "--port", "8008"]
      cwd: ~/git/kev
      startup_timeout_s: 600
    license: apache-2.0
```

### 3.2 Process and memory policy

- Models start lazily on first request (`start: lazy`, default) or at boot (`start: eager`).
- A launched child is stopped when the gateway exits.
- v0.2: `max_resident` and idle unload, so several large models can share one Mac's memory.

## 4. Target models

| Model | Runtime | License | Plan |
|---|---|---|---|
| jaredpalmer/kev-4b | kev.serve (MLX on Mac) | Apache-2.0 | v0.1 via `systemone_http` |
| convaiinnovations/laya | `pip install laya` | Apache-2.0 | v0.2 in-process backend |
| Cloudflare/clef, clef-flash | custom loader; GGUF and MLX community ports exist | Apache-2.0 | after laya; 27B needs a large Mac |
| sergolsub/knowline-12B-MLX-8bit | custom MLX script | Apache-2.0 | `mlx` backend |
| glide-mlx | MLX (GitHub) | to check | `mlx` backend |
| bespokelabs/Bespoke-Nimble-9B-v3 | PEFT on Qwen3.5-9B | **CC BY-NC 4.0** | non-commercial use only |

## 5. Open questions

1. Should the gateway normalise extras (for example map laya's `route` onto every model), or only pass them through? v0.1 passes through.
2. Memory budget on the target Mac, which decides `max_resident`.
3. Bind to 127.0.0.1 only, or to the LAN? v0.1 binds to localhost; set `USOS_API_KEY` before binding wider.
