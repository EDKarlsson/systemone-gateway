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

- One endpoint, `POST /v1/systemone` (TypeSafe System One shapes). Each request picks its model with `model`; `GET /v1/models` lists them.
- The gateway routes to servers that already speak System One: Unsloth Studio, llama-server (router mode, native decision GGUFs), the KnowLine front end, the glide-mlx server (GLiDE 27B), and kev.serve (MLX). It can launch them on demand.
- `usos.wrap` serves a model that ships inference code but no server (KnowLine-12B MLX's `knowline_mlx.py`). Needs `uv sync --extra mlx`. A `mock` model needs nothing.
- Design, API and roadmap: [docs/SPEC.md](docs/SPEC.md).

## Quick start (Apple Silicon Mac)

```bash
uv sync
cp models.example.yaml models.yaml                      # edit: drop upstreams you don't use
hf download ggml-org/Kev-4B-GGUF Kev-4B-Q8_0.gguf       # a 4.5 GB decision GGUF for the example below
uv run python -m usos.presets > llama-presets.ini       # GGUF decision models found on disk, for llama-server
export UNSLOTH_TOKEN=...                                # if your Unsloth server needs one
uv run usos --config models.yaml                        # http://127.0.0.1:8700
```

```bash
curl -s localhost:8700/v1/systemone -H 'content-type: application/json' -d '{
  "model": "kev-4b-gguf",
  "state": "I was charged twice for order 1182. Please refund one of the charges.",
  "questions": {
    "team":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}},
    "urgent": {"type": "noul", "instructions": "Does this need a reply today?"}
  }
}'
```

Question types are `choice`, `noul` (yes/no; the TypeSafe name) and `score`. Use `"model": "mock"` to try the API without loading anything. Logs go to `logs/` next to the config: `logs/usos.log` has one line per request (model, status, time, error) and each upstream's lifecycle; `logs/<upstream>.log` has the output of each server the gateway launched (for example `logs/llama.log`). Watch them with `tail -f logs/*.log`. `--log-dir ""` turns file logging off.

To see which configured models actually answer, run this while the gateway is up:

```bash
uv run usos check                    # every model, one at a time; or --model kev-4b-gguf --model glide-27b
```

It sends the example request above to each model and prints `ok`, `missing` (the upstream does not have the model, for example a GGUF not downloaded yet), `down` (upstream not running or failed to launch), or `rejected`, with the answer or the error. Models with a `launch` command are started as they are checked, so the first check of a large model can take minutes. `--json` prints one line per model; the exit status is 0 only if all are `ok`.

Set `USOS_API_KEY` to require `Authorization: Bearer <key>` on `/v1/*`.

## Tests

```bash
uv run pytest
```
