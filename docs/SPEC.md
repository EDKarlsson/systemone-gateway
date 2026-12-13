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
app ──HTTP──▶ gateway (FastAPI, default 127.0.0.1:8700)
                 │  validate request, pick backend by `model`
                 ▼
             Backend: start() · decide(request) · stop() · info()
                 ├─ systemone_http ──▶ Upstream (shared by every model it serves; can launch and supervise it)
                 │                      ├─ Unsloth Studio :8888     kev-4b, clef, nimble, laya (safetensors)
                 │                      ├─ llama-server router :8090 native decision GGUFs (kev-9b, ...)
                 │                      ├─ KnowLine front end :8080  PelaAI front end on a llama-server
                 │                      ├─ glide-mlx server :8790    GLiDE 27B on MLX
                 │                      ├─ usos.wrap :8791           KnowLine-12B MLX (knowline_mlx.py)
                 │                      └─ kev.serve :8008           kev-4b on MLX
                 └─ mock                 deterministic answers, for tests and client development
```

Every runtime Erik already uses speaks `POST /v1/systemone` (writ/eval/decider/runner/decide.py: Unsloth,
llama-server, the KnowLine front end, LocalRouter). So the gateway does not load models itself; it is one front
door that routes by name, starts servers on demand, and normalises errors.

A model that ships inference code but no server (knowline_mlx.py has a `KnowLine` class and a one-shot CLI only)
gets one from `usos.wrap`: a small System One server around any class with `from_pretrained(path)` and
`decide(state, questions)`. It runs as its own process, launched like any other upstream, so a large MLX model's
memory is released when the process stops and a crash does not take the gateway down. Model calls run on one worker
thread, as glide-mlx's server does, because MLX streams are per thread.

llama.cpp matters most here. Its README (tools/server, master, read 2026-12-12) says llama-server serves
`/v1/systemone` natively for GGUFs whose metadata declares a decision type (kev, laya, clef, nimble, ...), and that
its **router mode** loads and unloads several models on demand with LRU limits (`--models-max`,
`--models-memory-margin`). That already covers memory management for GGUF decision models, so the gateway leaves it
to the router instead of re-implementing it. `python -m usos.presets` writes the router's preset file from the GGUFs
found in `~/.cache/huggingface/hub` and `~/.lmstudio/models`.

### 3.1 Configuration (`models.yaml`)

```yaml
upstreams:
  unsloth: {base_url: http://127.0.0.1:8888, token_env: UNSLOTH_TOKEN, health_path: /api/settings/systemone}
  llama:
    base_url: http://127.0.0.1:8090
    health_path: /health
    launch: {command: [llama-server, --models-preset, llama-presets.ini, --port, "8090", --models-max, "2"]}
models:
  kev-4b: {backend: systemone_http, upstream: unsloth}
  laya:   {backend: systemone_http, upstream: unsloth, upstream_model: laya-english}
  kev-9b: {backend: systemone_http, upstream: llama}
```

- `upstream_model` is the `model` value sent upstream; the response reports the public name.
- `token_env` names an environment variable; tokens never go in the file.
- A model may give `base_url` (and `launch`) inline instead of naming an upstream.
- Full example: `models.example.yaml`.

### 3.2 Errors from upstreams

kev.serve refuses bad input with 422 and llama-server with 400; both become 422 with the upstream's message.
llama-server's 501 (not a decision model) stays 501. A connection failure marks the upstream down, returns 503, and
the next request re-checks or relaunches it.

### 3.3 Process policy

- An upstream with `launch` starts on the first request for any of its models (`start: eager` starts it at boot),
  waits for `health_path` to answer 200, and is stopped with its process group when the gateway exits.
- Memory inside one llama-server router: its own LRU limits (`--models-max`, `--models-memory-margin`). Unsloth
  manages its own. Neither can see models held by *other* processes (glide-mlx, the KnowLine front end, usos.wrap).
- One large model at a time (v0.2, `src/usos/residency.py`): models with `large: true` are resident one at a time.
  Before a large model answers, the gateway frees the previous large model if it was a different one:
  1. its upstream has `unload_path`: POST `{"model": <upstream model>}` there (llama-server router:
     `/models/unload?wait=1`), which frees that model and keeps the server;
  2. else, if the gateway launched that upstream, it stops the upstream's process group (every model on it stops);
  3. else (a server started by hand with no `unload_path`) it cannot free it, logs a warning and goes on.

  Unsloth Studio (clef): `POST /api/settings/systemone/unload` unloads its resident decision model; Studio holds
  one decision model at a time, so the route needs no model name. It is owner-only, so `UNSLOTH_TOKEN` must be the
  Studio owner's key. Studio also unloads a decision model served on llama.cpp or MLX after 300 s without a request
  (`IDLE_UNLOAD_S`); a PyTorch-served one stays until unloaded. Source: unslothai/unsloth `studio/backend`
  (`routes/settings.py`, `core/systemone/laya_runtime.py`), read 2026-12-13; not yet tried against a running Studio.

  Large models on the same upstream with no `unload_path` are left to that upstream. Requests already running on
  the upstream being freed finish first; switches are serialised, and small models never wait for one.
  `GET /v1/models` marks large models with `"large": true` and, when any is configured, adds
  `"large_model": {"resident": ..., "last_eviction": ...}`.

## 4. Target models

What Erik has run, from writ/eval/decider (logs and manifests, 2026-11 to 2026-12-12):

| Public name | Served by | Evidence | License |
|---|---|---|---|
| kev-4b, clef, nimble-9b-v3, laya | Unsloth Studio | `runner/logs/run.log`: kev-4b, nimble, clef ran 2026-12-12; laya mapped to `laya-english` in decide.py | Apache-2.0; nimble CC BY-NC 4.0 |
| kev-9b | llama-server, ggml-org/Kev-9B-GGUF Q8_0 | `benchmarks/local-llm/logs/llama_kev-9b_Q8_0.log` (Metal, M5 Max) | Apache-2.0 |
| knowline-31b | PelaAI front end + llama-server | `runner/knowline/README.md`; tested against a mock llama-server only | Apache-2.0 |
| kev-4b-mlx | kev.serve (MLX) | kev-4b model card; not run on this Mac yet | Apache-2.0 |
| kev-4b, laya, clef, nimble GGUFs | llama-server router | listed in models.py; not confirmed on disk | as above |
| knowline-31b-q8 | PelaAI front end + llama-server, Q8_0 GGUF | on disk in the HF cache (Q8_0 + mmproj) | Apache-2.0 |
| glide-27b | glide-mlx server, netprojects/GLiDE-27B-MLX-8bit | on disk; glide-mlx README: 203/204 same top answer as Fastino's code, M5 Max | Fastino Community License |
| knowline-12b | `usos.wrap` + knowline_mlx.py, sergolsub/knowline-12B-MLX-8bit | on disk; not run here yet | Apache-2.0 |
| (GLiDE-mlx-8bit) | glide-mlx | **download incomplete**: the cache folder has only `refs/main`, no snapshot | Fastino Community License |

## 5. Open questions

1. Should the gateway normalise extras (for example map laya's `route` onto every model), or only pass them through? v0.1 passes through.
2. Overlap: llama-server's router and LocalRouter (used in writ's eval) already route `/v1/systemone` by model name. This gateway's value is one front door across *different* runtimes (Unsloth, llama.cpp, MLX, custom front ends). If everything ends up as GGUF, the router alone may be enough.
3. Memory budget on the target Mac for large models served outside llama.cpp.
3. Bind to 127.0.0.1 only, or to the LAN? v0.1 binds to localhost; set `USOS_API_KEY` before binding wider.
