# Unified System One Model Server

## Overview

There is no one standard used to run the various system one / decision models.

Examples:

- <https://huggingface.co/sergolsub/knowline-12B-MLX-8bit/blob/main/knowline_mlx.py>
- <https://github.com/internet-projects/glide-mlx>

While others can run using unsloth model server:

- jaredpalmer/kev-4b
- ConvaiInnovations/laya
- Cloudflare/clef
- bespokelabs/Bespoke-Nimble-9B-v3

This project aims to create a unified way to server various decision models through a single endpoint.

## Status (v0.1)

- One endpoint, `POST /v1/systemone`, using the TypeSafe System One request and response shapes. Pick the model per request with `model`.
- Backends: `systemone_http` (proxies to a model's own System One server and can launch it for you; used for kev-4b) and `mock`.
- Design, API and roadmap: [docs/SPEC.md](docs/SPEC.md).

## Quick start (Apple Silicon Mac)

```bash
# 1. The gateway
uv sync
cp models.example.yaml models.yaml

# 2. kev-4b's own server, which the gateway launches on first request
git clone https://github.com/jaredpalmer/kev.git ~/src/kev
(cd ~/src/kev && uv sync --extra serve)

# 3. Run
uv run usos --config models.yaml          # listens on http://127.0.0.1:8700
```

```bash
curl -s localhost:8700/v1/systemone -H 'content-type: application/json' -d '{
  "model": "kev-4b",
  "state": "I was charged twice for order 1182. Please refund one of the charges.",
  "questions": {
    "team":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}},
    "urgent": {"type": "noul", "instructions": "Does this need a reply today?"}
  }
}'
```

The first kev-4b request downloads the Qwen3.5-4B base and adapter and can take several minutes. Use `"model": "mock"` to try the API without loading anything.

Set `USOS_API_KEY` to require `Authorization: Bearer <key>` on `/v1/*`.

## Tests

```bash
uv run pytest
```
