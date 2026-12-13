# CLAUDE.md

Project instructions for Claude Code. The shared rules for every coding agent live in `AGENTS.md`, imported here so
Claude Code reads them too (when a `CLAUDE.md` exists, Claude Code reads it instead of `AGENTS.md`, so the import is
needed). Keep project rules in `AGENTS.md` and only Claude-specific notes in this file.

@AGENTS.md

## Claude Code notes

- Before committing, run `uv run pytest -q`. For a docs-only change, say in the PR that tests were not re-run.
- Work on a feature branch and open a draft PR; the maintainer reviews and merges. Do not push to `main`.
- Real MLX and Metal runs need an Apple Silicon Mac. From a cloud or Linux session you can only test against
  `tests/fake_upstream.py`; say so in the PR rather than implying a real run.
- When reviewing (the `/code-review` command or Claude Code Review on a PR), follow "Code Review Rules" and
  "Claude review" in `AGENTS.md`
  (`REVIEW.md` includes it for Claude Code Review).
- Security-sensitive changes (auth, bind address, admin routes, file access, process launch) should be checked
  against the threat model in `SECURITY.md`.
