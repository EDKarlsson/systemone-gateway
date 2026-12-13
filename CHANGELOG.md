# Changelog

## Unreleased

- Admin API foundation for the dashboard (#12): `/admin/api` and `/ui` behind a local-only guard (Host allow-list,
  Origin and CSRF token checks, API key or session cookie when a key is set, off on non-loopback binds without a
  key). New config `server.dashboard`, `server.allowed_hosts`; new flag `--no-dashboard`. See SPEC 3.4.

## 0.1.0 (2026-12-13)

First release. Developed as `usos`; renamed to `systemone-gateway` (import package `systemone_gateway`) before release,
because USOS is the name of a widely used university records system and its public API.

- One endpoint, `POST /v1/systemone`, and `GET /v1/models` (docs/SPEC.md). The request's `model` field picks the model.
- Routes to servers that already speak System One: Unsloth Studio, llama-server in router mode, the KnowLine
  front end, glide-mlx and kev.serve. Upstreams with a `launch` command start on the first request.
- `systemone_gateway.wrap` serves a model that ships Python inference code but no server (KnowLine-12B MLX).
- One-large-model rule: models marked `large: true` are kept to one in memory; the gateway unloads (llama-server
  router, Unsloth Studio) or stops the previous one first.
- `systemone-gateway check`: one canned request per model, reported as ok / missing / down / rejected.
- `systemone-gateway bench`: the same labelled questions to every model, with accuracy, calibration and latency.
- Tested for real on Apple Silicon with kev-4b, kev-4b-gguf, kev-9b, laya, nimble-9b-v3, clef, glide-27b,
  knowline-12b and knowline-31b.
