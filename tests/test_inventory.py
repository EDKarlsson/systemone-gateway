"""Local model inventory (issue #18) on a synthetic HF cache and LM Studio folder. No real weights, no network."""
import hashlib
import os
from pathlib import Path

import httpx
import pytest

from test_control import LOCAL, Client
from systemone_gateway import inventory
from systemone_gateway.app import create_app
from systemone_gateway.config import Config, load

COMMIT = "c0ffee" + "0" * 34


def hf_repo(hub: Path, repo: str, files: dict[str, bytes] | None, commit: str = COMMIT, partial: bool = False):
    """A cache folder as huggingface_hub writes it: refs/main, blobs by hash, snapshot symlinks into blobs."""
    root = hub / f"models--{repo.replace('/', '--')}"
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(commit)
    (root / "blobs").mkdir(exist_ok=True)
    if files is not None:
        snap = root / "snapshots" / commit
        snap.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            blob = root / "blobs" / hashlib.sha256(repo.encode() + data).hexdigest()
            blob.write_bytes(data)
            (snap / name).symlink_to(os.path.relpath(blob, snap))
    if partial:
        (root / "blobs" / ("f" * 64 + ".incomplete")).write_bytes(b"x" * 7)
    return root


@pytest.fixture
def disk(tmp_path, monkeypatch):
    hub, lm = tmp_path / "hub", tmp_path / "home" / ".lmstudio" / "models"
    hf_repo(hub, "ggml-org/Kev-4B-GGUF", {"Kev-4B-Q8_0.gguf": b"g" * 100})
    hf_repo(hub, "mlx-community/clef-4bit", {"config.json": b'{"quantization": {"bits": 4, "group_size": 64}}',
                                             "model.safetensors": b"s" * 50}, commit="1" * 40)
    hf_repo(hub, "unsloth/kev-4b", {"config.json": b"{}", "model.safetensors": b"t" * 30}, commit="2" * 40)
    hf_repo(hub, "netprojects/GLiDE-mlx-8bit", None)                       # refs/main and nothing else
    hf_repo(hub, "org/half", {"config.json": b"{}"}, commit="3" * 40, partial=True)
    (lm / "lmstudio-community" / "Laya-GGUF").mkdir(parents=True)
    (lm / "lmstudio-community" / "Laya-GGUF" / "Laya-Q8_0.gguf").write_bytes(b"l" * 20)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return {"hf": hub, "lmstudio": lm, "tmp": tmp_path}


def cfg():
    return Config.model_validate({"server": {"log_dir": ""}, "upstreams": {
        "router": {"base_url": "http://127.0.0.1:8090"},
        "omlx": {"base_url": "http://127.0.0.1:9111", "kind": "omlx"},
        "wrapped": {"base_url": "http://127.0.0.1:8791",
                    "launch": {"command": ["python", "-m", "x", "hf://netprojects/GLiDE-mlx-8bit"]}},
    }, "models": {
        "kev-4b-gguf": {"backend": "systemone_http", "upstream": "router"},
        "kev-9b": {"backend": "systemone_http", "upstream": "router"},
        "clef": {"backend": "systemone_http", "upstream": "omlx", "upstream_model": "mlx-community--clef-4bit"},
        "glide": {"backend": "systemone_http", "upstream": "wrapped"},
        "mock": {"backend": "mock"},
    }})


def by_repo(inv):
    return {r["repo"]: r for r in inv["repos"]}


def test_formats_incomplete_and_sizes(disk):
    inv = inventory.scan(cfg())
    r = by_repo(inv)
    assert {k: (v["root"], v["format"]) for k, v in r.items()} == {
        "ggml-org/Kev-4B-GGUF": ("hf", "gguf"), "mlx-community/clef-4bit": ("hf", "mlx"),
        "unsloth/kev-4b": ("hf", "safetensors"), "netprojects/GLiDE-mlx-8bit": ("hf", "none"),
        "org/half": ("hf", "other"), "lmstudio-community/Laya-GGUF": ("lmstudio", "gguf")}
    assert r["ggml-org/Kev-4B-GGUF"]["size"] == 100 and r["ggml-org/Kev-4B-GGUF"]["incomplete"] is None
    assert r["ggml-org/Kev-4B-GGUF"]["revisions"] == [{"commit": COMMIT, "refs": ["main"], "files": 1, "size": 100}]
    assert "no files downloaded" in r["netprojects/GLiDE-mlx-8bit"]["incomplete"]
    assert "downloading or interrupted" in r["org/half"]["incomplete"]
    assert inv["warnings"] == []                    # the snapshot-less folder is reported as incomplete instead
    assert [x["exists"] for x in inv["roots"]] == [True, True]


def test_used_by_and_missing(disk):
    inv = inventory.scan(cfg())
    r = by_repo(inv)
    assert r["ggml-org/Kev-4B-GGUF"]["used_by"] == ["kev-4b-gguf"]       # presets maps the router name
    assert r["mlx-community/clef-4bit"]["used_by"] == ["clef"]           # oMLX's org--name
    assert r["netprojects/GLiDE-mlx-8bit"]["used_by"] == ["glide"]       # hf:// in a launch command
    assert {(m["model"], m["reason"]) for m in inv["missing"]} == {("kev-9b", "not on disk"),
                                                                   ("glide", "incomplete download")}
    kev9 = next(m for m in inv["missing"] if m["model"] == "kev-9b")
    assert kev9["download"] == "hf download ggml-org/Kev-9B-GGUF Kev-9B-Q8_0.gguf"


def test_example_config_references():
    """models.example.yaml's runtime `model`s and router names map to the repos they need."""
    refs = inventory.references(load(Path(__file__).parent.parent / "models.example.yaml"))
    flat = {r.repo for rs in refs.values() for r in rs}
    assert {"netprojects/GLiDE-27B-MLX-8bit", "sergolsub/knowline-12B-MLX-8bit", "ggml-org/Kev-4B-GGUF"} <= flat


def test_missing_roots_are_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "nope"))
    monkeypatch.setenv("HOME", str(tmp_path))
    inv = inventory.scan(cfg())
    assert inv["repos"] == [] and [x["exists"] for x in inv["roots"]] == [False, False]
    assert len(inv["missing"]) == 4


def test_delete_dry_run_then_hf_repo(disk):
    path = disk["hf"] / "models--ggml-org--Kev-4B-GGUF"
    plan = inventory.delete("hf", "ggml-org/Kev-4B-GGUF", confirm=False)
    assert plan == {"root": "hf", "repo": "ggml-org/Kev-4B-GGUF", "path": str(path), "size": 100, "deleted": False}
    assert path.is_dir()
    assert inventory.delete("hf", "ggml-org/Kev-4B-GGUF", confirm=True)["deleted"] is True
    assert not path.exists()
    assert (disk["hf"] / "models--mlx-community--clef-4bit").is_dir()            # nothing else touched


def test_delete_incomplete_and_lmstudio(disk):
    assert inventory.delete("hf", "netprojects/GLiDE-mlx-8bit", confirm=True)["deleted"]
    assert not (disk["hf"] / "models--netprojects--GLiDE-mlx-8bit").exists()
    assert inventory.delete("lmstudio", "lmstudio-community/Laya-GGUF", confirm=True)["deleted"]
    assert not (disk["lmstudio"] / "lmstudio-community" / "Laya-GGUF").exists()
    assert (disk["lmstudio"] / "lmstudio-community").is_dir()


@pytest.mark.parametrize("root,repo,status", [
    ("hf", "../etc", 404), ("hf", "/tmp", 404), ("lmstudio", "../../hub", 404), ("hf", "nope/nope", 404),
    ("disk", "ggml-org/Kev-4B-GGUF", 422)])
def test_delete_refuses_anything_the_scan_did_not_find(disk, root, repo, status):
    with pytest.raises(inventory.DeleteRefused) as e:
        inventory.delete(root, repo, confirm=True)
    assert e.value.status == status
    assert (disk["hf"] / "models--ggml-org--Kev-4B-GGUF").is_dir()


def test_symlinked_folders_outside_the_roots_are_neither_listed_nor_deleted(disk):
    outside = disk["tmp"] / "outside"
    (outside / "keep").mkdir(parents=True)
    (outside / "keep" / "weights.gguf").write_bytes(b"k")
    (disk["hf"] / "models--evil--link").symlink_to(outside, target_is_directory=True)
    (disk["lmstudio"] / "evil").symlink_to(outside, target_is_directory=True)
    (disk["lmstudio"] / "pub").mkdir()
    (disk["lmstudio"] / "pub" / "link").symlink_to(outside / "keep", target_is_directory=True)
    repos = by_repo(inventory.scan(cfg()))
    assert not {"evil/link", "evil/keep", "pub/link"} & set(repos)
    for root, repo in (("hf", "evil/link"), ("lmstudio", "evil/keep"), ("lmstudio", "pub/link")):
        with pytest.raises(inventory.DeleteRefused):
            inventory.delete(root, repo, confirm=True)
    assert (outside / "keep" / "weights.gguf").is_file()
    assert not inventory._inside(disk["lmstudio"] / "pub" / "link", disk["lmstudio"], 2)


def app():
    return create_app(cfg(), api_key="")


async def test_admin_api_lists_and_deletes_with_csrf(disk):
    a = app()
    async with Client(a) as c:
        inv = (await c.get("/admin/api/inventory")).json()
        assert "ggml-org/Kev-4B-GGUF" in by_repo(inv)
        raw = httpx.AsyncClient(transport=httpx.ASGITransport(app=a), base_url=LOCAL)
        r = await raw.post("/admin/api/inventory/delete", json={"root": "hf", "repo": "ggml-org/Kev-4B-GGUF",
                                                                 "confirm": True})
        assert r.status_code == 403                                         # no CSRF token
        await raw.aclose()
        body = {"root": "hf", "repo": "ggml-org/Kev-4B-GGUF"}
        r = await c.c.post("/admin/api/inventory/delete", json=body, headers=c.h)
        assert r.status_code == 200 and r.json()["deleted"] is False        # dry run without confirm
        r = await c.c.post("/admin/api/inventory/delete", json={**body, "confirm": True}, headers=c.h)
        assert r.status_code == 200 and r.json()["deleted"] is True
        assert not (disk["hf"] / "models--ggml-org--Kev-4B-GGUF").exists()
        r = await c.c.post("/admin/api/inventory/delete", json={**body, "confirm": True}, headers=c.h)
        assert r.status_code == 404


async def test_on_disk_page_and_delete_button(disk):
    a = app()
    async with Client(a) as c:
        page = (await c.get("/ui/disk")).text
        assert 'hx-get="/ui/partials/inventory"' in page and "On disk" in page
        part = (await c.get("/ui/partials/inventory")).text
        assert "mlx-community/clef-4bit" in part and "hf download ggml-org/Kev-9B-GGUF Kev-9B-Q8_0.gguf" in part
        assert 'hx-confirm="Delete lmstudio-community/Laya-GGUF' in part
        r = await c.c.post("/ui/actions/inventory/delete", content="root=lmstudio&repo=lmstudio-community%2FLaya-GGUF",
                           headers={**c.h, "content-type": "application/x-www-form-urlencoded"})
        assert r.status_code == 200 and "deleted" in r.text and r.headers["hx-trigger"] == "inventory-changed"
        assert not (disk["lmstudio"] / "lmstudio-community" / "Laya-GGUF").exists()


def test_ref_to_a_missing_commit_is_listed_as_unreadable(disk):
    """Seen on a real cache: a ref names a commit with no snapshot, so scan_cache_dir drops the whole repo."""
    root = hf_repo(disk["hf"], "unsloth/broken", {"config.json": b"{}"}, commit="4" * 40)
    (root / "refs" / "other").write_text("5" * 40)
    r = by_repo(inventory.scan(cfg()))["unsloth/broken"]
    assert r["incomplete"].startswith("huggingface_hub cannot read it: ") and "missing commit" in r["incomplete"]
    assert inventory.delete("hf", "unsloth/broken", confirm=False)["path"] == str(root)


def refs_cfg(*args):
    return Config.model_validate({"server": {"log_dir": ""}, "models": {
        f"m{i}": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{9000 + i}",
                  "launch": {"command": ["serve", a]}} for i, a in enumerate(args)}})


def test_hf_references_keep_file_revision_and_root(disk):
    """Codex review on PR 46: hf:// resolves only in the HF cache, at its revision (main by default), and needs
    the named file; an LM Studio copy or another revision does not count."""
    hf_repo(disk["hf"], "org/pinned", {"config.json": b"{}"}, commit="6" * 40)
    (disk["lmstudio"] / "only").mkdir()
    (disk["lmstudio"] / "only" / "inlm").mkdir()
    (disk["lmstudio"] / "only" / "inlm" / "w.gguf").write_bytes(b"w")
    inv = inventory.scan(refs_cfg(
        "hf://mlx-community/clef-4bit/model.safetensors",      # m0: there
        "hf://mlx-community/clef-4bit/absent.safetensors",     # m1: file missing
        "hf://org/pinned@" + "7" * 40,                         # m2: other revision only
        "hf://org/pinned@" + "6" * 12,                         # m3: commit prefix, there
        "hf://only/inlm",                                      # m4: only in LM Studio
    ))
    got = {m["model"]: m for m in inv["missing"]}
    assert set(got) == {"m1", "m2", "m4"}
    assert got["m1"]["reason"] == "absent.safetensors not downloaded"
    assert got["m1"]["download"] == "hf download mlx-community/clef-4bit absent.safetensors"
    assert got["m2"]["reason"] == f"revision {'7' * 40} not in the cache"
    assert got["m2"]["download"] == f"hf download org/pinned --revision {'7' * 40}"
    assert got["m4"]["reason"] == "not on disk"
    assert by_repo(inv)["only/inlm"]["used_by"] == []


def test_router_presets_count_lm_studio_copies(disk):
    """presets.find looks in LM Studio too, so a router GGUF there is not missing."""
    (disk["lmstudio"] / "ggml-org" / "Laya-GGUF").mkdir(parents=True)
    (disk["lmstudio"] / "ggml-org" / "Laya-GGUF" / "Laya-Q8_0.gguf").write_bytes(b"l")
    c = Config.model_validate({"server": {"log_dir": ""}, "upstreams": {"r": {"base_url": "http://127.0.0.1:8090"}},
                               "models": {"laya-gguf": {"backend": "systemone_http", "upstream": "r"}}})
    inv = inventory.scan(c)
    assert inv["missing"] == []
    assert by_repo(inv)["ggml-org/Laya-GGUF"]["used_by"] == ["laya-gguf"]


def test_folder_references_and_local_runtime_models(disk, tmp_path, monkeypatch):
    """Codex review on PR 46: hf://org/name/<folder> resolves to a folder in the snapshot, and a runtime `model`
    that is an existing local folder is a path (runtimes.Settings.weights), not a repo id."""
    hf_repo(disk["hf"], "org/nested", {"weights": b""}, commit="8" * 40)          # placeholder, replaced below
    snap = disk["hf"] / "models--org--nested" / "snapshots" / ("8" * 40)
    (snap / "weights").unlink()
    (snap / "weights").mkdir()
    blob = disk["hf"] / "models--org--nested" / "blobs" / "w1"
    blob.write_bytes(b"x")
    (snap / "weights" / "model.safetensors").symlink_to(os.path.relpath(blob, snap / "weights"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "mine").mkdir(parents=True)
    c = Config.model_validate({"server": {"log_dir": ""}, "upstreams": {
        "k": {"runtime": "kev", "model": "models/mine", "options": {"checkout": str(tmp_path)}},
        "n": {"base_url": "http://127.0.0.1:9100", "launch": {"command": ["serve", "hf://org/nested/weights"]}},
    }, "models": {"local": {"backend": "systemone_http", "upstream": "k"},
                  "nested": {"backend": "systemone_http", "upstream": "n"}}})
    assert inventory.references(c)["local"] == []
    assert inventory.scan(c)["missing"] == []


def test_preset_names_only_count_for_router_upstreams(disk):
    """Codex review on PR 46: kev-9b served by Unsloth Studio does not need the router's GGUF."""
    c = Config.model_validate({"server": {"log_dir": ""}, "upstreams": {
        "studio": {"base_url": "http://127.0.0.1:8888", "kind": "unsloth"},
        "router": {"base_url": "http://127.0.0.1:8090", "kind": "llama-router"}},
        "models": {"kev-9b": {"backend": "systemone_http", "upstream": "studio"},
                   "kev-4b-gguf": {"backend": "systemone_http", "upstream": "studio"},
                   "r": {"backend": "systemone_http", "upstream": "router", "upstream_model": "kev-9b"}}})
    refs = inventory.references(c)
    assert refs["kev-9b"] == [] and refs["kev-4b-gguf"] == []
    inv = inventory.scan(c)
    assert [m["model"] for m in inv["missing"]] == ["r"]
    assert by_repo(inv)["ggml-org/Kev-4B-GGUF"]["used_by"] == []
