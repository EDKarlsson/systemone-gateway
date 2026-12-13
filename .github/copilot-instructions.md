# Copilot instructions for systemone-gateway

The full project rules are in `AGENTS.md` at the repository root, including a "Code Review Rules" section, and
the threat model is in `SECURITY.md`. Copilot code review reads `AGENTS.md` as well, so this file only adds how
to review and the few rules that matter most.

## Project in one paragraph

A local Python/FastAPI gateway on `127.0.0.1:8700`. It serves exactly two public routes, `POST /v1/systemone` and
`GET /v1/models` (defined in `docs/SPEC.md`), and routes each request by its `model` field to an upstream System
One server (llama-server, Unsloth Studio, glide-mlx and others) or to a model wrapped by `systemone_gateway.wrap`.
Tests (`uv run pytest`) use a fake upstream and toy deciders, never real models.

## How to review

- Report bugs, security problems, contract changes and missing tests. Skip style, naming and formatting comments
  unless they hide a bug; there is no linter in CI, so keep review comments to things that change behaviour.
- Be specific: name the file and line, the input that breaks it, and the fix. One comment per problem.
- Do not ask for changes that the PR description already explains as out of scope.

## Rules to check on every PR

- **Contract:** no new request format, inference endpoint or required request field. Response shape changes need a
  matching `docs/SPEC.md` change. The response must name the public model, not the upstream's internal name.
- **Secrets:** no token in code, config, tests, logs, exceptions or responses. Tokens are read from the environment
  variable named by `token_env`; the gateway key is `SYSTEMONE_GATEWAY_API_KEY`, compared with
  `hmac.compare_digest`.
- **Exposure:** default bind stays `127.0.0.1`. With `SYSTEMONE_GATEWAY_API_KEY` set, every `/v1/*` route needs it.
- **Dashboard and admin (`/ui`, `/admin/api/*`):** Host allow-list on every route; same-origin `Origin` plus CSRF
  token on POST, PUT, PATCH and DELETE; no CORS headers; off on a non-loopback bind unless an API key is set;
  file access confined to `log_dir` and the scanned cache roots.
- **Commands and code loading:** upstream `launch` commands and `wrap --module` come only from local config or the
  command line, never from a request. No `shell=True`.
- **Async:** no blocking calls (sync HTTP, `time.sleep`, inference) on the event loop.
- **Tests:** new behaviour has a test that runs without a GPU, MLX, network or model download.
- **Evidence:** the PR says whether it was tested against a real model (and which) or only the fake upstream.
- **Docs:** plain prose with no em-dashes; no personal names or home-directory paths in committed files.
