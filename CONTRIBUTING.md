# Contributing to systemone-gateway

Thanks for helping. systemone-gateway is a small gateway, so the bar for changes is: keep the public contract stable and keep it testable without real models.

## Setup

```bash
uv sync                 # Python 3.11+, installs the dev group (pytest)
uv run pytest           # must pass; CI runs it on Linux for every PR
```

The test suite uses a fake upstream (`tests/fake_upstream.py`) and toy deciders (`tests/fixtures/`), so it needs no models, GPU, MLX or Metal. Real model runs (MLX or GGUF on Apple Silicon) are not in CI.

## Ground rules

Coding agents and automated reviewers follow [AGENTS.md](AGENTS.md), which expands these rules. To report a security problem, see [SECURITY.md](SECURITY.md); please do not open a public issue for it.

- **The API is fixed by [docs/SPEC.md](docs/SPEC.md).** `POST /v1/systemone` and `GET /v1/models`; the request's `model` field picks the model. Do not add a new request format. If a change needs the contract to move, open an issue first.
- **Check before building.** llama-server's router mode and LocalRouter already route `/v1/systemone` by model name. Before adding a gateway feature, check whether one of them already covers it, and say what you found in the PR.
- **No secrets in files.** Tokens are read from environment variables named in the config (`token_env`). Do not commit `models.yaml`, `.env` files or logs.
- **Say how a change was tested.** In the PR, state whether it was tested against a real model (which one, on what machine) or only against the fake upstream.
- **Adding a model:** add an entry to `models.example.yaml` (with a `license` label from the model's Hugging Face repo), a row to the license table in the README, and a row in SPEC section 4 if it needs a new upstream.
- **Style:** small, focused PRs; tests for new behaviour; plain prose in docs.

## Pull requests

Planned work is in [docs/ROADMAP.md](docs/ROADMAP.md) and tracked as GitHub issues with acceptance criteria; pick one, or open one with the Task template before a larger change.

1. Branch from `main`.
2. Make the change with tests; run `uv run pytest`.
3. Open a PR describing what changed, why, and how it was tested.

## Releases (maintainers)

1. Set `version` in `pyproject.toml` and move the CHANGELOG entry out of "unreleased"; merge that to `main`.
2. Tag the merge commit `v<version>` and push the tag. `.github/workflows/publish.yml` checks that the tag
   matches the version, runs the tests, builds, and publishes to PyPI through trusted publishing (no token).

By contributing you agree that your contribution is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
