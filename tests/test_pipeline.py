import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load_module("prepare_splits", REPO_ROOT / "lessons" / "06_prepare_splits.py")
runner = load_module("run_evals", REPO_ROOT / "evals" / "run_evals.py")


def make_record(index, review_status="reviewed", split="train_candidate"):
    root = f"G-{index}"
    leaf = f"A-{index}"
    return {
        "id": f"synthetic-attack-tree-{index:03d}",
        "title": f"Fictional scenario {index}",
        "task": prep.TASK_PROMPT,
        "system": f"Fictional system number {index} with a login page.",
        "assets": ["user accounts"],
        "assumptions": ["Passwords may be reused."],
        "attack_tree": {
            "root_id": root,
            "nodes": [
                {
                    "id": root,
                    "type": "goal",
                    "label": f"Goal {index}",
                    "operator": "OR",
                    "likelihood": 4,
                    "impact": 4,
                },
                {"id": leaf, "type": "attack", "label": f"Attack {index}", "operator": "LEAF"},
            ],
            "edges": [{"parent": root, "child": leaf, "relation": "OR"}],
        },
        "mitigations": ["Enable MFA."],
        "uncertainty": ["Unknown attacker capability."],
        "evidence_refs": [f"synthetic:case-{index}"],
        "review_status": review_status,
        "split": split,
    }


def make_assistant_output(record):
    return json.dumps(
        {key: record[key] for key in ("attack_tree", "mitigations", "uncertainty", "evidence_refs")}
    )


def write_dataset(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def read_ids(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {json.loads(row["messages"][2]["content"])["attack_tree"]["root_id"] for row in rows}


def test_record_to_messages_shape():
    messages = prep.record_to_messages(make_record(1))["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    user = json.loads(messages[1]["content"])
    assert set(user) == {"task", "system", "assets", "assumptions"}
    assistant = json.loads(messages[2]["content"])
    assert set(assistant) == {"attack_tree", "mitigations", "uncertainty", "evidence_refs"}


def test_split_excludes_unreviewed_and_is_deterministic(tmp_path):
    dataset = tmp_path / "curated.jsonl"
    records = [make_record(i) for i in range(1, 5)]
    records.append(make_record(5, review_status="synthetic_unreviewed"))
    write_dataset(dataset, records)

    out = tmp_path / "splits"
    assert prep.main(["--dataset", str(dataset), "--output-dir", str(out), "--seed", "42"]) == 0
    ids = read_ids(out / "train.jsonl") | read_ids(out / "valid.jsonl")
    assert ids == {"G-1", "G-2", "G-3", "G-4"}

    out2 = tmp_path / "splits2"
    prep.main(["--dataset", str(dataset), "--output-dir", str(out2), "--seed", "42"])
    assert (out / "train.jsonl").read_text(encoding="utf-8") == (out2 / "train.jsonl").read_text(
        encoding="utf-8"
    )

    out3 = tmp_path / "splits3"
    assert (
        prep.main(["--dataset", str(dataset), "--output-dir", str(out3), "--include-unreviewed"])
        == 0
    )
    ids3 = read_ids(out3 / "train.jsonl") | read_ids(out3 / "valid.jsonl")
    assert ids3 == {"G-1", "G-2", "G-3", "G-4", "G-5"}


def test_split_rejects_invalid_records(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    bad = make_record(9)
    bad["attack_tree"]["edges"] = []
    write_dataset(dataset, [bad])
    out = tmp_path / "splits"
    assert (
        prep.main(["--dataset", str(dataset), "--output-dir", str(out), "--include-unreviewed"])
        == 1
    )
    assert not (out / "train.jsonl").exists()


def test_score_response_valid_output():
    score = runner.score_response(make_assistant_output(make_record(1)))
    assert score["json_valid"] is True
    assert score["required_fields_ok"] is True
    assert score["tree_errors"] == []
    assert score["evidence_errors"] == []
    assert score["node_count"] == 2
    assert score["edge_count"] == 1
    assert runner.structural_pass(score) is True


def test_score_response_extracts_fenced_json():
    payload = make_assistant_output(make_record(2))
    score = runner.score_response(f"Here is the tree:\n```json\n{payload}\n```\n")
    assert score["json_valid"] is True
    assert runner.structural_pass(score) is True


def test_score_response_rejects_broken_output():
    score = runner.score_response("I cannot help with that.")
    assert score["json_valid"] is False
    assert runner.structural_pass(score) is False


def test_score_response_flags_invalid_tree_and_evidence():
    record = make_record(3)
    record["attack_tree"]["edges"] = [
        {"parent": record["attack_tree"]["root_id"], "child": "A-UNKNOWN", "relation": "OR"}
    ]
    record["evidence_refs"] = ["no-colon-here"]
    score = runner.score_response(make_assistant_output(record))
    assert score["json_valid"] is True
    assert score["tree_errors"]
    assert score["evidence_errors"]
    assert runner.structural_pass(score) is False
