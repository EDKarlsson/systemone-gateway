# Model comparison (`systemone-gateway bench`)

`systemone-gateway bench` sends the same labelled `choice` questions to every model of a running gateway and reports
accuracy, calibration and latency side by side. See `uv run systemone-gateway bench --help` for the item format.

## Run of 2026-12-12 (real models, Apple Silicon Mac, 128 GB)

All nine configured decision models, through one gateway, one model at a time. Large models were marked
`large: true` and the Unsloth upstream had `unload_path`, so the gateway freed each large model before loading the
next (the log shows five unloads or stops). `knowline-31b` in this run is KnowLine-31B-Gen1 (Q4_K_S GGUF), since
replaced by Gen2 (see the last section). Columns:

- `accuracy`: share of items where the model's choice is the labelled answer.
- `p_right`: mean probability the model gave the labelled answer. `brier`: mean Brier score over the options (0 is perfect).
- `cold_s`: the first request, which includes loading the model. `median_s`, `p90_s`: the other requests.

### Bundled sample (`src/systemone_gateway/bench_sample.json`, 25 items)

Routing, sentiment, yes/no and intent questions with unambiguous answers. Every model gets all 25 right, so this set
checks that a model is wired up and calibrated, not which model is better.

| model | n | accuracy | p_right | brier | cold_s | median_s | p90_s |
|---|---|---|---|---|---|---|---|
| laya | 25 | 1.000 | 0.861 | 0.061 | 0.79 | 0.012 | 0.023 |
| kev-4b | 25 | 1.000 | 0.901 | 0.025 | 2.02 | 0.030 | 0.032 |
| kev-4b-gguf | 25 | 1.000 | 0.899 | 0.026 | 2.21 | 0.054 | 0.055 |
| nimble-9b-v3 | 25 | 1.000 | 0.995 | 0.000 | 3.79 | 0.095 | 0.101 |
| kev-9b | 25 | 1.000 | 0.901 | 0.028 | 4.10 | 0.046 | 0.049 |
| knowline-12b | 25 | 1.000 | 0.938 | 0.029 | 6.17 | 0.157 | 0.163 |
| clef | 25 | 1.000 | 0.976 | 0.003 | 11.44 | 0.284 | 0.303 |
| glide-27b | 25 | 1.000 | 0.980 | 0.009 | 18.64 | 0.374 | 0.400 |
| knowline-31b | 25 | 1.000 | 0.960 | 0.021 | 13.42 | 0.510 | 0.544 |

### Requirement-quality set (115 items, private, not included)

Checks on software requirements from a private eval: set A (NASA-style checks on "shall" statements,
70 items), B (statement-of-work checks, 30) and C (does a design text cover a requirement: yes / partial / no, 15).
Harder and longer than the sample, so it separates the models.

| model | n | accuracy | p_right | brier | cold_s | median_s | p90_s | errors |
|---|---|---|---|---|---|---|---|---|
| laya | 100 | 0.370 | 0.416 | 0.796 | 0.53 | 0.013 | 0.016 | 15 |
| kev-4b | 115 | 0.522 | 0.480 | 0.548 | 2.09 | 0.043 | 0.194 | 0 |
| kev-4b-gguf | 115 | 0.522 | 0.480 | 0.548 | (loaded) | 0.058 | 0.312 | 0 |
| nimble-9b-v3 | 115 | 0.591 | 0.556 | 0.571 | 4.18 | 0.116 | 0.479 | 0 |
| kev-9b | 115 | 0.530 | 0.521 | 0.518 | 3.91 | 0.070 | 0.386 | 0 |
| knowline-12b | 115 | 0.687 | 0.623 | 0.423 | 4.86 | 0.235 | 1.702 | 0 |
| clef | 115 | 0.626 | 0.622 | 0.534 | 7.93 | 0.400 | 1.637 | 0 |
| glide-27b | 115 | 0.722 | 0.709 | 0.377 | 9.92 | 0.429 | 2.426 | 0 |
| knowline-31b | 115 | 0.739 | 0.685 | 0.348 | 9.92 | 0.875 | 5.056 | 0 |

Accuracy by set:

| model | A (70) | B (30) | C (15) |
|---|---|---|---|
| laya | 0.31 | 0.50 | - (all 15 over its 512-token window) |
| kev-4b | 0.51 | 0.57 | 0.47 |
| kev-4b-gguf | 0.51 | 0.57 | 0.47 |
| nimble-9b-v3 | 0.63 | 0.50 | 0.60 |
| kev-9b | 0.57 | 0.43 | 0.53 |
| knowline-12b | 0.79 | 0.53 | 0.53 |
| clef | 0.71 | 0.50 | 0.47 |
| glide-27b | 0.83 | 0.53 | 0.60 |
| knowline-31b | 0.84 | 0.57 | 0.60 |

Notes:

- laya's 15 errors are Unsloth's 422 "State and questions exceed the Laya context window" on set C, whose items
  carry long design excerpts; its accuracy is over the 100 items it could read.
- kev-4b (Unsloth) and kev-4b-gguf (llama-server) give the same answers; kev-4b-gguf was already loaded by the
  sample run, so its cold time on this set is not a load time.
- 115 items is a small set: a difference of 0.05 in accuracy is about 6 items. Sets B and C are smaller still
  (30 and 15), too few to rank models on by themselves.
- Part of this set's labels are one reviewer's judgement.

To reproduce (gateway running on 8700):

```bash
uv run systemone-gateway bench --out sample_rows.csv
uv run systemone-gateway bench --set <your set>.json --by-category --out set_rows.csv
```

## Clef and a chat model on oMLX (2026-12-13)

oMLX 0.8.5 on the same Mac, through the gateway, bundled sample. `clef-omlx` is `mlx-community/clef-4bit`, which oMLX
runs with Clef's decision head; `qwen-coder-omlx` is a chat model (Qwen2.5-Coder-7B-Instruct MLX 4-bit) that oMLX
scores from option-letter probabilities. The `clef` row is the Unsloth run above, for comparison.

| model | n | accuracy | p_right | brier | cold_s | median_s | p90_s |
|---|---|---|---|---|---|---|---|
| clef (Unsloth, 2026-12-12) | 25 | 1.000 | 0.976 | 0.003 | 11.44 | 0.284 | 0.303 |
| clef-omlx | 25 | 1.000 | 0.974 | 0.004 | 3.90 | 0.200 | 0.207 |
| qwen-coder-omlx | 25 | 0.880 | 0.861 | 0.179 | 1.51 | 0.062 | 0.065 |

- clef-omlx's cold time is from `systemone-gateway check`, which loaded it just before the bench (the bench's own
  first request took 0.41 s).
- Both are marked `large`; moving from clef-omlx to qwen-coder-omlx unloaded Clef through oMLX's
  `/v1/models/{model}/unload`.
- The 4-bit Clef matches the Unsloth Clef's accuracy and calibration on this easy set. It was not run on the
  harder 115-item set.

## KnowLine-31B-Gen2 (2026-12-18)

`PelaAI/KnowLine-31B-Gen2`, bf16 weights, on the same Mac through the gateway, with the `knowline` upstream from
`models.example.yaml` (PelaAI's `knowline_server.py`, `--backend hf --device mps`). Bundled sample. The Gen1 row is the
Q4_K_S GGUF run above, for comparison.

| model | n | accuracy | p_right | brier | cold_s | median_s | p90_s |
|---|---|---|---|---|---|---|---|
| knowline-31b (Gen1 Q4_K_S, 2026-12-12) | 25 | 1.000 | 0.960 | 0.021 | 13.42 | 0.510 | 0.544 |
| knowline-31b (Gen2 bf16) | 25 | 0.960 | 0.952 | 0.032 | 24.68 | 0.336 | 0.403 |

- The cold time is from `systemone-gateway check`, which loaded the model just before the bench.
- The one miss is `sentiment-06`, labelled neutral, answered positive (neutral got 0.40).
- Long states are slow, because this backend reads the whole prompt again for every question. Three questions took
  58 s on a 2,600-token state (which the front end writes twice) and 171 s on a 10,200-token state (written once).
- Memory: 62 GB once loaded, 88 GB after the long requests above.
- Not run on the 115-item set.
