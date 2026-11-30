"""Validate curated records and write MLX-LM chat-format train/validation splits."""

import argparse
import importlib.util
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "curated" / "synthetic_attack_trees.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "splits"

_validator_spec = importlib.util.spec_from_file_location(
    "validate_dataset", SCRIPT_DIR / "05_validate_dataset.py"
)
validate_dataset = importlib.util.module_from_spec(_validator_spec)
_validator_spec.loader.exec_module(validate_dataset)

TASK_PROMPT = "Generate an evidence-grounded attack tree for the described fictional system."

SYSTEM_PROMPT = (
    "You are a threat-modeling assistant for fictional systems. "
    "Respond with a single JSON object and nothing else, containing the keys "
    "'attack_tree', 'mitigations', 'uncertainty', and 'evidence_refs'. "
    "'attack_tree' is an object with 'root_id', 'nodes', and 'edges'. "
    "Each node has 'id', 'type' ('goal' or 'attack'), 'label', and 'operator' "
    "('OR', 'AND', or 'LEAF'); internal nodes use 'OR' or 'AND', leaf nodes use 'LEAF', "
    "and each edge has 'parent', 'child', and 'relation' matching the parent operator. "
    "'likelihood' and 'impact' are optional integers from 1 to 5. "
    "'mitigations', 'uncertainty', and 'evidence_refs' are non-empty lists of strings; "
    "each evidence reference uses 'prefix:value' format."
)


def build_user_content(system, assets, assumptions, task=TASK_PROMPT):
    """Build the user message payload shared by training data and evaluation."""
    return json.dumps(
        {"task": task, "system": system, "assets": assets, "assumptions": assumptions},
        ensure_ascii=False,
    )


def record_to_messages(record):
    """Convert one curated record into an MLX-LM chat-formatted example."""
    user = build_user_content(
        record["system"], record["assets"], record["assumptions"], record["task"]
    )
    assistant = json.dumps(
        {
            "attack_tree": record["attack_tree"],
            "mitigations": record["mitigations"],
            "uncertainty": record["uncertainty"],
            "evidence_refs": record["evidence_refs"],
        },
        ensure_ascii=False,
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def load_curated_records(path):
    """Load and validate a curated JSONL file; return records, errors, and warnings."""
    records = []
    errors = []
    warnings = []
    seen_ids = set()
    seen_titles = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
                continue
            record_errors, record_warnings = validate_dataset.validate_record(
                record, line_no, seen_ids, seen_titles
            )
            errors.extend(record_errors)
            warnings.extend(record_warnings)
            if not record_errors:
                records.append(record)
    return records, errors, warnings


def split_records(records, valid_fraction, seed):
    """Deterministically split records into train and validation lists."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 2:
        return shuffled, []
    n_valid = max(1, round(len(shuffled) * valid_fraction))
    return shuffled[n_valid:], shuffled[:n_valid]


def write_jsonl(path, rows):
    """Write rows as JSON Lines, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    """Run dataset validation, conversion, and splitting from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"curated JSONL dataset (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"split output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-fraction", type=float, default=0.2)
    parser.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="include synthetic_unreviewed records (excluded by default)",
    )
    args = parser.parse_args(argv)

    if not args.dataset.is_file():
        print(f"ERROR: dataset file not found: {args.dataset}")
        return 1
    records, errors, warnings = load_curated_records(args.dataset)
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        print(f"FAIL: {len(errors)} validation error(s); fix the dataset before splitting")
        return 1

    if args.include_unreviewed:
        usable = list(records)
        excluded_count = 0
    else:
        usable = [r for r in records if r["review_status"] != "synthetic_unreviewed"]
        excluded_count = len(records) - len(usable)
    if len(usable) < 2:
        print(
            "FAIL: need at least 2 usable records for a train/validation split; "
            "review the records first or pass --include-unreviewed"
        )
        return 1

    train_records, valid_records = split_records(usable, args.valid_fraction, args.seed)
    write_jsonl(args.output_dir / "train.jsonl", [record_to_messages(r) for r in train_records])
    if valid_records:
        write_jsonl(args.output_dir / "valid.jsonl", [record_to_messages(r) for r in valid_records])
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "seed": args.seed,
        "valid_fraction": args.valid_fraction,
        "total_records": len(records),
        "excluded_unreviewed": excluded_count,
        "train": len(train_records),
        "validation": len(valid_records),
        "train_ids": [r["id"] for r in train_records],
        "validation_ids": [r["id"] for r in valid_records],
    }
    report_path = args.output_dir / "split-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS: wrote {len(train_records)} train and {len(valid_records)} validation "
        f"example(s) to {args.output_dir} ({excluded_count} unreviewed record(s) excluded)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
