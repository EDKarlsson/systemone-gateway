"""systemone-gateway bench: ask every model the same labelled questions through a running gateway and compare accuracy and latency.

usage: systemone-gateway bench [--set FILE] [--url URL] [--model NAME ...] [--skip NAME ...] [--limit N] [--out FILE.csv]
                  [--by-category] [--json]

The set is a JSON list, or an object with an "items" list (item fields as below). Each item:
    {"id": "...", "state": "text the model reads", "question": "instructions",
     "options": ["billing", "shipping"], "answer": 0, "keys": true, "category": "optional group name"}
`options` become the `criteria` of one `choice` question. With "keys": true the options are the criteria keys
(short answer words); otherwise the keys are A, B, C... and the options their descriptions. `answer` is the index
of the right option, or null to record the answer without scoring it. The default set is the small bundled
sample (src/systemone_gateway/bench_sample.json).

Models are benchmarked one at a time, so a launch-on-first-request upstream loads one model at a time; the first
request of each model is timed apart ("cold", includes loading) and left out of the latency columns.
Per model it reports: n scored, accuracy, mean probability given to the right answer, Brier score (lower is
better), median and p90 latency of the warm requests, and errors. --out writes one CSV row per item and answer.
The API key, if the gateway needs one, is read from SYSTEMONE_GATEWAY_API_KEY.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

SAMPLE = Path(__file__).with_name("bench_sample.json")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_set(path: str | Path) -> list[dict]:
    raw = json.loads(Path(path).read_text())
    items = raw["items"] if isinstance(raw, dict) else raw
    for i, it in enumerate(items):
        it.setdefault("id", str(i))
        if not it.get("options") or not (it.get("state") or it.get("question")):
            raise ValueError(f"item {it['id']}: needs options and a state or question")
    return items


def keys_of(item: dict) -> list[str]:
    return list(item["options"]) if item.get("keys") else list(LETTERS[:len(item["options"])])


def request_for(item: dict, model: str) -> dict:
    keys = keys_of(item)
    q = {"type": "choice", "instructions": item.get("question") or None,
         "criteria": dict(zip(keys, item["options"]))}
    return {"model": model, "state": item.get("state") or item["question"], "questions": {"answer": q}}


def ask(client: httpx.Client, item: dict, model: str) -> dict:
    """One request; returns a result row (never raises for HTTP or answer problems)."""
    keys = keys_of(item)
    row = {"model": model, "id": item["id"], "category": item.get("category", ""), "answer": None,
           "expected": keys[item["answer"]] if isinstance(item.get("answer"), int) else None}
    t = time.perf_counter()
    try:
        r = client.post("/v1/systemone", json=request_for(item, model))
    except httpx.HTTPError as e:
        return {**row, "seconds": round(time.perf_counter() - t, 3), "error": f"{type(e).__name__}: {e}"}
    row["seconds"] = round(time.perf_counter() - t, 3)
    if r.status_code != 200:
        return {**row, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
    try:
        a = r.json()["answers"]["answer"]
    except (ValueError, KeyError, TypeError):
        return {**row, "error": "no answer in response"}
    probs = a.get("probabilities") or {}
    row["answer"] = a.get("choice")
    if row["expected"] is not None:
        total = sum(float(probs.get(k, 0)) for k in keys)
        if total > 0:      # Brier over the options, from the model's own probabilities when it gives them
            p = {k: float(probs.get(k, 0)) / total for k in keys}
            row["p_right"] = round(p[row["expected"]], 4)
            row["brier"] = round(sum((p[k] - (k == row["expected"])) ** 2 for k in keys), 4)
        row["correct"] = row["answer"] == row["expected"]
    return row


def summarize(model: str, rows: list[dict]) -> dict:
    scored = [r for r in rows if "correct" in r]
    warm = [r["seconds"] for r in rows[1:] if "error" not in r]
    pr = [r["p_right"] for r in scored if "p_right" in r]
    br = [r["brier"] for r in scored if "brier" in r]

    def mean(xs):
        return round(statistics.fmean(xs), 3) if xs else None
    return {
        "model": model, "n": len(scored), "errors": sum("error" in r for r in rows),
        "accuracy": mean([float(r["correct"]) for r in scored]), "p_right": mean(pr), "brier": mean(br),
        "cold_s": rows[0]["seconds"] if rows else None,
        "median_s": round(statistics.median(warm), 3) if warm else None,
        "p90_s": round(statistics.quantiles(warm, n=10)[-1], 3) if len(warm) >= 2 else (warm[0] if warm else None),
    }


def by_category(rows: list[dict]) -> str:
    """Accuracy per model (rows) and category (columns); each cell is accuracy and, in brackets, items scored."""
    cats = sorted({r["category"] for r in rows if "correct" in r})
    models = list(dict.fromkeys(r["model"] for r in rows))
    out = [["model"] + cats]
    for m in models:
        cells = []
        for c in cats:
            xs = [r["correct"] for r in rows if r["model"] == m and r["category"] == c and "correct" in r]
            cells.append(f"{sum(xs) / len(xs):.2f} ({len(xs)})" if xs else "-")
        out.append([m] + cells)
    w = [max(len(r[i]) for r in out) for i in range(len(out[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in out)


def _fmt(x) -> str:
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def table(summaries: list[dict]) -> str:
    cols = ["model", "n", "accuracy", "p_right", "brier", "cold_s", "median_s", "p90_s", "errors"]
    rows = [cols] + [[_fmt(s[c]) for c in cols] for s in summaries]
    w = [max(len(r[i]) for r in rows) for i in range(len(cols))]
    return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="systemone-gateway bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", default=str(SAMPLE), help="item file (default: the bundled sample)")
    ap.add_argument("--url", default=os.environ.get("SYSTEMONE_GATEWAY_URL", "http://127.0.0.1:8700"))
    ap.add_argument("--model", action="append", help="benchmark only this model (repeatable); default: all")
    ap.add_argument("--skip", action="append", default=[], help="leave this model out (repeatable)")
    ap.add_argument("--limit", type=int, help="use only the first N items")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per request, including launch")
    ap.add_argument("--out", help="write one CSV row per item and model here")
    ap.add_argument("--json", action="store_true", help="print one JSON summary per model instead of a table")
    ap.add_argument("--by-category", action="store_true", help="also print accuracy per item category")
    a = ap.parse_args(argv)

    items = load_set(a.set)[: a.limit]
    headers = {"authorization": f"Bearer {k}"} if (k := os.environ.get("SYSTEMONE_GATEWAY_API_KEY")) else {}
    with httpx.Client(base_url=a.url, headers=headers, timeout=a.timeout) as client:
        try:
            r = client.get("/v1/models", timeout=10)
            r.raise_for_status()
            listed = r.json()["models"]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            print(f"systemone-gateway bench: cannot list models at {a.url}/v1/models: {e}", file=sys.stderr)
            return 2
        configured = [m["name"] for m in listed if m.get("backend") != "mock"]
        unknown = [m for m in (a.model or []) if m not in configured]
        if unknown:
            print(f"systemone-gateway bench: not configured: {', '.join(unknown)}", file=sys.stderr)
            return 2
        names = [m for m in (a.model or configured) if m not in a.skip]
        all_rows, summaries = [], []
        for name in names:
            print(f"  {name}: {len(items)} items", file=sys.stderr, flush=True)
            rows = [ask(client, it, name) for it in items]
            all_rows += rows
            s = summarize(name, rows)
            summaries.append(s)
            print(json.dumps(s) if a.json else f"  {name}: accuracy {_fmt(s['accuracy'])}, {s['errors']} errors",
                  file=sys.stdout if a.json else sys.stderr, flush=True)
    if a.out:
        fields = ["model", "id", "category", "expected", "answer", "correct", "p_right", "brier", "seconds", "error"]
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
    if not a.json:
        print(table(summaries))
        if a.by_category:
            print("\n" + by_category(all_rows))
    return 0 if summaries and not any(s["errors"] for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
