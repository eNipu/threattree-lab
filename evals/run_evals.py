"""Run held-out attack-tree scenarios against a model and score the outputs."""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS = REPO_ROOT / "examples" / "scenarios"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "inference-fast.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "reports"

_validator_spec = importlib.util.spec_from_file_location(
    "validate_dataset", REPO_ROOT / "lessons" / "05_validate_dataset.py"
)
validate_dataset = importlib.util.module_from_spec(_validator_spec)
_validator_spec.loader.exec_module(validate_dataset)

_prep_spec = importlib.util.spec_from_file_location(
    "prepare_splits", REPO_ROOT / "lessons" / "06_prepare_splits.py"
)
prepare_splits = importlib.util.module_from_spec(_prep_spec)
_prep_spec.loader.exec_module(prepare_splits)

REQUIRED_OUTPUT_FIELDS = ("attack_tree", "mitigations", "uncertainty", "evidence_refs")
LIST_OUTPUT_FIELDS = ("mitigations", "uncertainty", "evidence_refs")
FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)
BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(text):
    """Extract the first JSON object from raw model output, fenced or not."""
    candidates = [text.strip()]
    candidates.extend(match.group(1) for match in FENCE_RE.finditer(text))
    candidates.extend(match.group(0) for match in BRACE_RE.finditer(text))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def score_response(text):
    """Score one raw model response with structural, model-free checks."""
    result = {
        "json_valid": False,
        "required_fields_ok": False,
        "tree_errors": [],
        "evidence_errors": [],
        "node_count": 0,
        "edge_count": 0,
    }
    output = extract_json_object(text)
    if output is None:
        return result
    result["json_valid"] = True
    missing = [field for field in REQUIRED_OUTPUT_FIELDS if field not in output]
    lists_ok = all(
        isinstance(output.get(field), list)
        and bool(output[field])
        and all(isinstance(item, str) and item.strip() for item in output[field])
        for field in LIST_OUTPUT_FIELDS
    )
    result["required_fields_ok"] = not missing and lists_ok
    tree = output.get("attack_tree")
    if isinstance(tree, dict):
        validate_dataset.validate_tree(tree, "output", result["tree_errors"])
        nodes = tree.get("nodes")
        edges = tree.get("edges")
        result["node_count"] = len(nodes) if isinstance(nodes, list) else 0
        result["edge_count"] = len(edges) if isinstance(edges, list) else 0
    references = output.get("evidence_refs")
    if isinstance(references, list):
        for index, reference in enumerate(references, start=1):
            if (
                not isinstance(reference, str)
                or ":" not in reference
                or not reference.split(":", 1)[1].strip()
            ):
                result["evidence_errors"].append(
                    f"evidence ref {index} must use 'prefix:value' format"
                )
    return result


def structural_pass(score):
    """Return True when a scored response passes every automated check."""
    return (
        score["json_valid"]
        and score["required_fields_ok"]
        and not score["tree_errors"]
        and not score["evidence_errors"]
    )


def load_inference_config(path):
    """Load an inference YAML config."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def generate_response(model, tokenizer, messages, config, max_tokens_override=None):
    """Generate one response with MLX-LM and return the text and latency."""
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(config.get("enable_thinking", False)),
    )
    mx.random.seed(int(config.get("seed", 42)))
    started = time.perf_counter()
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens_override or int(config.get("max_tokens", 2048)),
        sampler=make_sampler(
            temp=float(config.get("temperature", 0.7)),
            top_p=float(config.get("top_p", 0.8)),
            top_k=int(config.get("top_k", 20)),
        ),
    )
    return response, time.perf_counter() - started


def main(argv=None):
    """Run all scenarios through the model and write a scored report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=DEFAULT_SCENARIOS,
        help=f"directory of scenario .md files (default: {DEFAULT_SCENARIOS})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"inference YAML config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument("--model", default=None, help="override the model in the config")
    parser.add_argument("--adapter", type=Path, default=None, help="optional LoRA adapter path")
    parser.add_argument("--output", type=Path, default=None, help="report path")
    parser.add_argument("--max-tokens", type=int, default=None, help="override config max_tokens")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N scenarios")
    parser.add_argument("--offline", action="store_true", help="use cached model files only")
    args = parser.parse_args(argv)

    if not args.scenarios.is_dir():
        print(f"ERROR: scenario directory not found: {args.scenarios}")
        return 1
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    config = load_inference_config(args.config)
    model_id = args.model or config["model"]

    import mlx.core as mx
    from mlx_lm import load

    if not mx.metal.is_available():
        print("ERROR: this evaluation requires an available Apple Metal GPU.")
        return 1
    mx.set_default_device(mx.gpu)
    model, tokenizer = load(model_id, adapter_path=str(args.adapter) if args.adapter else None)

    scenario_files = sorted(args.scenarios.glob("*.md"))
    if args.limit:
        scenario_files = scenario_files[: args.limit]
    if not scenario_files:
        print(f"ERROR: no scenario files found in {args.scenarios}")
        return 1

    cases = []
    for path in scenario_files:
        system_text = path.read_text(encoding="utf-8").strip()
        messages = [
            {"role": "system", "content": prepare_splits.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": prepare_splits.build_user_content(
                    system_text, [], [], prepare_splits.TASK_PROMPT
                ),
            },
        ]
        response, latency = generate_response(model, tokenizer, messages, config, args.max_tokens)
        score = score_response(response)
        score.update(
            {
                "scenario": path.name,
                "latency_seconds": latency,
                "generated_tokens": len(tokenizer.encode(response)),
                "response": response,
            }
        )
        cases.append(score)
        status = "PASS" if structural_pass(score) else "FAIL"
        print(
            f"{status}: {path.name} ({latency:.1f}s, {score['generated_tokens']} tokens, "
            f"{score['node_count']} nodes)"
        )

    passed = sum(1 for case in cases if structural_pass(case))
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "model": model_id,
        "adapter": str(args.adapter) if args.adapter else None,
        "config": str(args.config),
        "sampling": {
            key: config.get(key)
            for key in ("enable_thinking", "temperature", "top_p", "top_k", "max_tokens", "seed")
        },
        "offline": args.offline,
        "device": str(mx.default_device()),
        "peak_mlx_memory_gb": mx.get_peak_memory() / 1e9,
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "structural_pass": passed,
            "json_valid": sum(1 for case in cases if case["json_valid"]),
            "tree_valid": sum(
                1 for case in cases if case["json_valid"] and not case["tree_errors"]
            ),
            "mean_latency_seconds": sum(case["latency_seconds"] for case in cases) / len(cases),
            "total_generated_tokens": sum(case["generated_tokens"] for case in cases),
        },
        "scope": "Automated structural checks only; human rubric scoring is in evals/README.md.",
    }
    if args.output is not None:
        output = args.output
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        output = DEFAULT_OUTPUT_DIR / f"eval-{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS: evaluated {len(cases)} scenario(s), {passed} structural pass(es). Report: {output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
