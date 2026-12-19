"""What model weights are on disk, and which configured models use them (issue #18, SPEC 3.6).

Two roots are scanned: the Hugging Face hub cache (`HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`, as `config.local_path` resolves `hf://`) and LM Studio's `~/.lmstudio/models`
(`<publisher>/<name>/<files>`). The HF cache is read with `huggingface_hub.scan_cache_dir`; repo folders it cannot
read (for example `refs/main` with no `snapshots/`, which an interrupted download leaves) are listed as
incomplete instead of dropped.

Deletes only remove an entry this scan returned, by its path from the scan, never a path built from request
input: HF repos through huggingface_hub's delete strategy, the rest (incomplete HF folders, LM Studio folders)
with rmtree after checking the folder is a real directory directly under its root. Every call here does
blocking file I/O; async callers run it in a worker thread.
"""
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from . import presets
from .config import Config

ROOTS = ("hf", "lmstudio")


def hf_root() -> Path:
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.path.expanduser(os.environ.get("HF_HOME") or "~/.cache/huggingface"), "hub")
    return Path(hub)


def lmstudio_root() -> Path:
    return Path(os.path.expanduser("~/.lmstudio/models"))


def roots() -> dict[str, Path]:
    return {"hf": hf_root(), "lmstudio": lmstudio_root()}


@dataclass
class Entry:
    root: str                        # "hf" or "lmstudio"
    repo: str                        # "org/name"
    path: Path
    format: str = "none"             # gguf, mlx, safetensors, other, none
    size: int = 0                    # bytes on disk
    files: list[str] = field(default_factory=list)
    revisions: list[dict] = field(default_factory=list)
    incomplete: str | None = None    # why the download looks unfinished
    used_by: list[str] = field(default_factory=list)
    rev_files: dict[str, set[str]] = field(default_factory=dict)    # commit ("" in LM Studio) -> file paths
    rev_refs: dict[str, set[str]] = field(default_factory=dict)     # commit -> refs such as "main"

    def public(self) -> dict:
        return {"root": self.root, "repo": self.repo, "path": str(self.path), "format": self.format,
                "size": self.size, "files": self.files, "revisions": self.revisions,
                "incomplete": self.incomplete, "used_by": self.used_by}


def classify(repo: str, files: list[str], config_json: dict | None) -> str:
    """The weights' format from file names. MLX is a heuristic: "mlx" in the repo name, or an mlx-lm style
    `quantization` block in config.json (transformers uses `quantization_config`)."""
    names = [f.lower() for f in files]
    if any(n.endswith(".gguf") for n in names):
        return "gguf"
    weights = [n for n in names if n.endswith((".safetensors", ".npz"))]
    if weights and ("mlx" in repo.lower() or isinstance((config_json or {}).get("quantization"), dict)):
        return "mlx"
    if any(n.endswith(".safetensors") for n in weights):
        return "safetensors"
    return "other" if files else "none"


def _read_json(path: Path) -> dict | None:
    try:
        if path.is_file() and path.stat().st_size < 1_000_000:
            data = json.loads(path.read_text())
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        pass
    return None


def _repo_from_folder(name: str) -> str | None:
    """'models--org--name' -> 'org/name'; other repo types (datasets, spaces) -> None."""
    if not name.startswith("models--"):
        return None
    org, sep, rest = name[len("models--"):].partition("--")
    return f"{org}/{rest}" if sep and org and rest else None


def _incomplete_blobs(repo_path: Path) -> list[Path]:
    blobs = repo_path / "blobs"
    try:
        return [p for p in blobs.iterdir() if p.name.endswith(".incomplete")]
    except OSError:
        return []


def _rel(f, rev) -> str:
    """A cached file's path inside its snapshot ("weights/model.safetensors"); `file_name` is only the base name."""
    try:
        return Path(f.file_path).relative_to(rev.snapshot_path).as_posix()
    except ValueError:
        return f.file_name


def scan_hf(root: Path) -> tuple[list[Entry], list[str]]:
    if not root.is_dir():
        return [], []
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir(root)
    out, seen = [], set()
    for r in info.repos:
        if r.repo_type != "model":
            continue
        seen.add(Path(r.repo_path).name)
        files = sorted({_rel(f, rev) for rev in r.revisions for f in rev.files})
        main = next((rev for rev in r.revisions if "main" in rev.refs), None) or \
            max(r.revisions, key=lambda rev: rev.last_modified, default=None)
        cfg = _read_json(Path(main.snapshot_path) / "config.json") if main else None
        e = Entry("hf", r.repo_id, Path(r.repo_path), classify(r.repo_id, files, cfg), int(r.size_on_disk), files,
                  [{"commit": rev.commit_hash, "refs": sorted(rev.refs), "files": len(rev.files),
                    "size": int(rev.size_on_disk)} for rev in r.revisions],
                  rev_files={rev.commit_hash: {_rel(f, rev) for f in rev.files} for rev in r.revisions},
                  rev_refs={rev.commit_hash: set(rev.refs) for rev in r.revisions})
        partial = _incomplete_blobs(e.path)
        if partial:
            e.size += sum(p.stat().st_size for p in partial if p.is_file())
            e.incomplete = f"{len(partial)} file(s) still downloading or interrupted"
        out.append(e)
    # Folders scan_cache_dir could not read (it reports them as warnings) are unfinished downloads.
    for child in sorted(root.iterdir()):
        repo = _repo_from_folder(child.name)
        if repo is None or child.name in seen or child.is_symlink() or not child.is_dir():
            continue
        why = next((str(w) for w in info.warnings if str(child) in str(w)), "")
        out.append(Entry("hf", repo, child, "none", _du(child), incomplete=(
            "no files downloaded yet (refs but no snapshots)" if not (child / "snapshots").is_dir()
            else "huggingface_hub cannot read it: " + why.replace(f" ({child}).", "").replace(str(child), "")[:200]
            if why else "huggingface_hub cannot read it")))
    warnings = [str(w) for w in info.warnings if not any(e.incomplete and str(e.path) in str(w) for e in out)]
    return out, warnings


def _du(path: Path) -> int:
    total = 0
    for dirpath, _, names in os.walk(path):
        for n in names:
            try:
                total += os.lstat(os.path.join(dirpath, n)).st_size
            except OSError:
                pass
    return total


def scan_lmstudio(root: Path) -> list[Entry]:
    out = []
    if not root.is_dir():
        return out
    for pub in sorted(root.iterdir()):
        if pub.is_symlink() or not pub.is_dir() or pub.name.startswith("."):
            continue
        for repo_dir in sorted(pub.iterdir()):
            if repo_dir.is_symlink() or not repo_dir.is_dir() or repo_dir.name.startswith("."):
                continue
            repo = f"{pub.name}/{repo_dir.name}"
            files = sorted(str(p.relative_to(repo_dir)) for p in repo_dir.rglob("*") if p.is_file())
            e = Entry("lmstudio", repo, repo_dir, classify(repo, files, _read_json(repo_dir / "config.json")),
                      _du(repo_dir), files, rev_files={"": set(files)})
            if any(f.endswith((".part", ".download", ".incomplete")) for f in files):
                e.incomplete = "partial download files present"
            out.append(e)
    return out


class Ref(NamedTuple):
    """What a configured model needs on disk. `revision` None: any revision will do; `roots`: where the thing
    that loads it looks (`hf://` and runtimes resolve only in the HF cache; `presets.find` looks in both)."""
    repo: str
    file: str | None = None
    revision: str | None = "main"
    roots: tuple[str, ...] = ("hf",)

    def download(self) -> str:
        rev = f" --revision {self.revision}" if self.revision not in (None, "main") else ""
        return f"hf download {self.repo}" + (f" {self.file}" if self.file else "") + rev


def _hf_ref(value: str) -> Ref | None:
    """'hf://org/name[@rev][/file]' as `config.local_path` reads it; 'org/name[@rev]' as a runtime's `model`."""
    if value.startswith("hf://"):
        org, _, rest = value[len("hf://"):].partition("/")
        name, _, file = rest.partition("/")
    elif value.startswith(("/", "~", ".")) or value.count("/") != 1:
        return None
    else:
        (org, name), file = value.split("/"), ""
    name, _, rev = name.partition("@")
    return Ref(f"{org}/{name}", file or None, rev or "main") if org and name else None


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


def references(cfg: Config) -> dict[str, list[Ref]]:
    """Per configured model, what it needs on disk, as far as the config says: an upstream's runtime `model`,
    `hf://` references in launch commands and options (with their revision and file), the decision GGUF that
    `presets` maps a llama-server router name to, and oMLX's `org--name` model names."""
    out = {}
    for name, m in cfg.models.items():
        refs: list[Ref] = []
        found = cfg.upstream_for(name)
        u = found[1] if found else None
        texts = list(_strings(m.options)) + list(_strings(m.launch.model_dump() if m.launch else {}))
        if u is not None:
            texts += list(_strings(u.launch.model_dump() if u.launch else {})) + list(_strings(u.options))
            # As runtimes.Settings.weights: an existing folder is a local path, not a repo id.
            if u.model and not os.path.isdir(os.path.expanduser(u.model)) and (r := _hf_ref(u.model)):
                refs.append(r)
        for t in texts:
            if "hf://" in t and (r := _hf_ref(t[t.index("hf://"):].split()[0])):
                refs.append(r)
        um = m.upstream_model or name
        # Only a llama-server router reads the presets; `kind` unset counts, as router configs often leave it out.
        if um in presets.DECISION_GGUFS and u is not None and u.kind in (None, "llama-router"):
            repo, fname, _ = presets.DECISION_GGUFS[um]
            refs.append(Ref(repo, fname, None, ("hf", "lmstudio")))
        elif u is not None and u.kind == "omlx" and "--" in um:
            org, _, rest = um.partition("--")
            refs.append(Ref(f"{org}/{rest}", None, None))
        out[name] = list(dict.fromkeys(refs))
    return out


def _has(files: set[str], path: str) -> bool:
    """`path` is a file of the snapshot or a folder in it (`hf://org/name/weights` may name a folder)."""
    path = path.strip("/")
    return path in files or any(f.startswith(path + "/") for f in files)


def _shortfall(ref: Ref, entries: list[Entry]) -> str | None:
    """None when one of `entries` (same repo) has what `ref` needs, else why not."""
    entries = [e for e in entries if e.root in ref.roots]
    if not entries:
        return "not on disk"
    why = "incomplete download"
    for e in entries:
        if e.root == "hf" and ref.revision is not None:
            revs = [c for c, refs in e.rev_refs.items() if ref.revision in refs or c.startswith(ref.revision)]
            if not revs:
                why = f"revision {ref.revision} not in the cache" if e.rev_files else why
                continue
        else:
            revs = list(e.rev_files)
        if ref.file is None and revs:
            return None
        if ref.file is not None and any(_has(e.rev_files[c], ref.file) for c in revs):
            return None
        if ref.file is not None and revs:
            why = f"{ref.file} not downloaded"
    return why


def scan(cfg: Config, where: dict[str, Path] | None = None) -> dict:
    """The inventory: every repo under the roots, which configured models use it, and which are missing."""
    where = where or roots()
    hf, warnings = scan_hf(where["hf"])
    entries = hf + scan_lmstudio(where["lmstudio"])
    by_repo: dict[str, list[Entry]] = {}
    for e in entries:
        by_repo.setdefault(e.repo.lower(), []).append(e)
    missing = []
    for model, refs in references(cfg).items():
        for ref in refs:
            same = by_repo.get(ref.repo.lower(), [])
            for e in same:
                if e.root in ref.roots and model not in e.used_by:
                    e.used_by.append(model)
            why = _shortfall(ref, same)
            if why:
                missing.append({"model": model, "repo": ref.repo, "file": ref.file, "revision": ref.revision,
                                "download": ref.download(), "reason": why})
    return {"roots": [{"name": k, "path": str(p), "exists": p.is_dir()} for k, p in where.items()],
            "repos": [e.public() for e in sorted(entries, key=lambda e: (e.root, e.repo.lower()))],
            "missing": missing, "warnings": warnings,
            "size": sum(e.size for e in entries)}


class DeleteRefused(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def _inside(path: Path, root: Path, depth: int) -> bool:
    """`path` is a real directory exactly `depth` levels under `root`, with no symlink and no `..` on the way."""
    if path.is_symlink():
        return False
    try:
        real_root, real = root.resolve(strict=True), path.resolve(strict=True)
        rel = Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
    except (OSError, ValueError):
        return False
    return real.is_dir() and len(rel.parts) == depth and ".." not in rel.parts and real == real_root / rel


def delete(root_name: str, repo: str, confirm: bool, where: dict[str, Path] | None = None) -> dict:
    """Delete one repo from one root. Without `confirm`, only says what would be freed (a dry run)."""
    where = where or roots()
    if root_name not in ROOTS:
        raise DeleteRefused(422, f"root must be one of {', '.join(ROOTS)}")
    root = where[root_name]
    entries = scan_hf(root)[0] if root_name == "hf" else scan_lmstudio(root)
    entry = next((e for e in entries if e.repo == repo), None)
    if entry is None:
        raise DeleteRefused(404, f"no repo {repo!r} in the {root_name} root")
    if not _inside(entry.path, root, 1 if root_name == "hf" else 2):
        raise DeleteRefused(403, f"refusing to delete {entry.path}: not a folder directly under the {root_name} root")
    plan = {"root": root_name, "repo": repo, "path": str(entry.path), "size": entry.size, "deleted": False}
    if not confirm:
        return plan
    if root_name == "hf" and entry.revisions:
        from huggingface_hub import scan_cache_dir
        strategy = scan_cache_dir(root).delete_revisions(*[r["commit"] for r in entry.revisions])
        touched = {Path(p) for p in strategy.repos} | {Path(p).parent.parent for p in strategy.snapshots}
        if touched - {entry.path}:                 # revisions shared a hash with another repo: refuse
            raise DeleteRefused(409, "the delete would touch another repo; delete it with `hf cache` instead")
        strategy.execute()
        if entry.path.is_dir():                    # leftover .incomplete blobs or refs
            shutil.rmtree(entry.path)
    else:
        shutil.rmtree(entry.path)
    plan["deleted"] = True
    return plan
