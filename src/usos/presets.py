"""Write a llama-server router preset (INI) for the native decision GGUFs found on this Mac.

    uv run python -m usos.presets > llama-presets.ini
    llama-server --models-preset llama-presets.ini --port 8090 --models-max 2

llama.cpp serves POST /v1/systemone natively for GGUFs whose metadata declares a decision type (kev, laya, clef,
nimble, ...); see tools/server/README.md in ggml-org/llama.cpp. Each section name below becomes the router's model
name, which is what `upstream_model` in models.yaml must match. Models not found on disk are written as comments.
"""
import glob
import os
import sys

HOME = os.path.expanduser("~")
HF_HUB = os.environ.get("HF_HUB_CACHE", f"{HOME}/.cache/huggingface/hub")
LMSTUDIO = f"{HOME}/.lmstudio/models"

# router model name -> (hf repo, file name, extra preset keys)
# The repos are the ggml-org decision GGUFs listed in writ/eval/decider/runner/models.py. Laya runs at its training
# context (c = 0, 512 tokens per that file) and needs the whole prompt in one ubatch (llama-server README).
DECISION_GGUFS: dict[str, tuple[str, str, dict[str, str]]] = {
    "kev-9b": ("ggml-org/Kev-9B-GGUF", "Kev-9B-Q8_0.gguf", {}),
    "kev-4b-gguf": ("ggml-org/Kev-4B-GGUF", "Kev-4B-Q8_0.gguf", {}),
    "nimble-9b-v3-gguf": ("ggml-org/Bespoke-Nimble-9B-v3-GGUF", "Bespoke-Nimble-9B-v3-Q8_0.gguf", {}),
    "clef-gguf": ("ggml-org/Clef-GGUF", "Clef-Q4_K_M.gguf", {}),
    "laya-gguf": ("ggml-org/Laya-GGUF", "Laya-Q8_0.gguf", {"c": "0"}),
}

# Settings writ's decide.py used for every llama-server decision run (-ngl 99 -fa on -c 16384 -b 8192 -ub 8192
# -np 1 --cache-ram 0); the README recommends cache-ram 0 for decision models.
GLOBAL = {"n-gpu-layers": "99", "flash-attn": "on", "c": "16384", "b": "8192", "ub": "8192", "np": "1", "cache-ram": "0"}


def find(repo: str, fname: str) -> str | None:
    hits = sorted(glob.glob(f"{HF_HUB}/models--{repo.replace('/', '--')}/snapshots/*/{fname}"))
    hits += glob.glob(f"{LMSTUDIO}/{repo}/{fname}")
    return hits[-1] if hits else None


def render(found: dict[str, str | None]) -> str:
    lines = ["version = 1", "", "[*]"] + [f"{k} = {v}" for k, v in GLOBAL.items()]
    for name, (repo, fname, extra) in DECISION_GGUFS.items():
        path = found.get(name)
        lines.append("")
        if path is None:
            lines.append(f"; [{name}] not found on disk: hf download {repo} {fname}")
            continue
        lines += [f"[{name}]", f"model = {path}"] + [f"{k} = {v}" for k, v in extra.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    found = {name: find(repo, fname) for name, (repo, fname, _) in DECISION_GGUFS.items()}
    for name, path in found.items():
        repo, fname, _ = DECISION_GGUFS[name]
        print(f"found   {name}: {path}" if path else f"missing {name}: hf download {repo} {fname}", file=sys.stderr)
    if not any(found.values()):
        print("no decision GGUFs found; download one of the above, then run this again", file=sys.stderr)
    sys.stdout.write(render(found))


if __name__ == "__main__":
    main()
