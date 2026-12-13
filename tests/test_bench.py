"""systemone-gateway bench against a real gateway in front of the fake upstream, which always picks the first option."""
import csv
import json

from test_check import gateway  # noqa: F401  (fixture)
from systemone_gateway.bench import SAMPLE, load_set, main, request_for, summarize


def test_sample_set_is_well_formed():
    items = load_set(SAMPLE)
    assert len(items) >= 20 and len({i["id"] for i in items}) == len(items)
    for it in items:
        assert 0 <= it["answer"] < len(it["options"])
        req = request_for(it, "m")
        assert list(req["questions"]["answer"]["criteria"]) == it["options"]


def test_letter_keys_when_options_are_descriptions():
    req = request_for({"id": "x", "state": "s", "question": "q", "options": ["red thing", "blue thing"]}, "m")
    assert req["questions"]["answer"]["criteria"] == {"A": "red thing", "B": "blue thing"}


def test_bench_scores_each_model(gateway, tmp_path, capsys):  # noqa: F811
    items = [{"id": "a", "state": "s", "question": "q", "options": ["x", "y"], "answer": 0, "keys": True},
             {"id": "b", "state": "s", "question": "q", "options": ["x", "y"], "answer": 1, "keys": True},
             {"id": "c", "state": "s", "question": "q", "options": ["x", "y"], "answer": None, "keys": True}]
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"items": items}))
    out = tmp_path / "rows.csv"
    code = main(["--url", gateway, "--set", str(path), "--model", "kev", "--model", "dead",
                 "--out", str(out), "--json", "--timeout", "5"])
    s = {r["model"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert s["kev"]["n"] == 2 and s["kev"]["accuracy"] == 0.5 and s["kev"]["errors"] == 0
    assert s["kev"]["p_right"] == 0.5 and s["kev"]["brier"] == 1.0
    assert s["dead"]["errors"] == 3 and s["dead"]["accuracy"] is None
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 6 and rows[0]["answer"] == "x"
    assert code == 1                                  # dead had errors


def test_cold_request_is_left_out_of_latency():
    rows = [{"seconds": 30.0}, {"seconds": 1.0}, {"seconds": 2.0}, {"seconds": 3.0}]
    s = summarize("m", rows)
    assert s["cold_s"] == 30.0 and s["median_s"] == 2.0


def test_by_category_table():
    from systemone_gateway.bench import by_category
    rows = [{"model": "m", "category": "a", "correct": True}, {"model": "m", "category": "a", "correct": False},
            {"model": "m", "category": "b", "correct": True}, {"model": "m", "category": "b", "error": "x"}]
    t = by_category(rows)
    assert "0.50 (2)" in t and "1.00 (1)" in t
