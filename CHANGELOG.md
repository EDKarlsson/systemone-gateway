# Changelog

## 0.1.0 (unreleased)

First release.

- One endpoint, `POST /v1/systemone`, and `GET /v1/models` (docs/SPEC.md). The request's `model` field picks the model.
- Routes to servers that already speak System One: Unsloth Studio, llama-server in router mode, the KnowLine
  front end, glide-mlx and kev.serve. Upstreams with a `launch` command start on the first request.
- `usos.wrap` serves a model that ships Python inference code but no server (KnowLine-12B MLX).
- One-large-model rule: models marked `large: true` are kept to one in memory; the gateway unloads (llama-server
  router, Unsloth Studio) or stops the previous one first.
- `usos check`: one canned request per model, reported as ok / missing / down / rejected.
- `usos bench`: the same labelled questions to every model, with accuracy, calibration and latency.
- Tested for real on Apple Silicon with kev-4b, kev-4b-gguf, kev-9b, laya, nimble-9b-v3, clef, glide-27b,
  knowline-12b and knowline-31b.
