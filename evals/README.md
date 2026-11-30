# Evals

Development/test cases and the scoring rubric for attack-tree outputs.

## Files

- `run_evals.py` — runs every scenario in `examples/scenarios/` through a model
  (base or LoRA adapter) and writes a scored report to `artifacts/reports/`.
- `examples/scenarios/*.md` — fictional system descriptions (the eval inputs).
- `examples/expected/*.json` — synthetic, unreviewed reference answers used for
  human comparison; they are not ground truth and must not be used to tune
  hyperparameters.

## Run

```sh
.venv/bin/python evals/run_evals.py                          # baseline, fast config
.venv/bin/python evals/run_evals.py --adapter artifacts/adapters/pilot
.venv/bin/python evals/run_evals.py --config configs/inference-thinking.yaml --limit 3
```

Reports include the exact model, adapter, config, sampling parameters, per-case
latency and token counts, peak MLX memory, and the structural scores below.

## Automated structural checks (computed by `run_evals.py`)

| Check | Meaning |
| --- | --- |
| `json_valid` | Output contains one parseable JSON object (fenced or raw). |
| `required_fields_ok` | `attack_tree`, `mitigations`, `uncertainty`, `evidence_refs` present; the three lists are non-empty strings. |
| `tree_errors` | Graph rules from `lessons/05_validate_dataset.py`: one root, root is `goal` with OR/AND, unique ids, edges reference known nodes, relation matches parent operator, LEAF nodes have no children, no cycles, no unreachable nodes. |
| `evidence_errors` | Every evidence ref uses `prefix:value` format. |
| `node_count` / `edge_count` | Tree size. |
| `latency_seconds` / `generated_tokens` / `peak_mlx_memory_gb` | Resource measurements. |

## Human rubric (score 1–5 per case, compare against `examples/expected/`)

1. **Prerequisite fit** — are the leaf attacks plausible given the system description and assumptions?
2. **Source support** — does each `evidence_refs` entry plausibly support the claim it is attached to?
3. **Mitigation relevance** — do mitigations actually reduce the described attack paths?
4. **Uncertainty honesty** — are unknowns stated instead of hidden?
5. **AND/OR logic** — does the operator structure match the intended semantics (AND = all children required)?

## Protocol

- Establish the **baseline** (unmodified model, `configs/inference-fast.yaml`) before training.
- Compare base vs. adapter on the **same scenarios with the same config**; only final-test scenarios stay untouched until the frozen experiment.
- Change **one factor per experiment** (adapter, thinking mode, model size).
- A lower training loss is not evidence of a better threat model; use these scores plus latency/token measurements.
- Never select hyperparameters using final-test failures.
