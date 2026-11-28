"""Synthetic-only advice/risk and preservation checks; no training or gateway."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("derived_host", HERE / "evidence_host.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def same_function(old, new, name):
    return ast.dump(function(old, name), include_attributes=False) == ast.dump(function(new, name), include_attributes=False)


def regression(values):
    return [{"outputs": {"value": value}} for value in values]


def stub(mode, *, iteration=2, improved=True, evaluated=True, passes=True):
    host.STUB_MODE = mode
    before, after = 10., 9. if improved else 10.
    start = {"round_index": iteration, "max_output_tokens": 128, "current_validation": {"metrics": {"rmse": before}}}
    instance = host.LocalHost("B", HERE, start, [], [])
    instance.candidate_metrics = {"rmse": after}
    instance.events = ["history_request"]
    instance.test_host_diagnostics["risk_check"] = {"evaluated": evaluated, "passes": passes}
    evidence = {"parent_value": before, "candidate_value": after, "current_metric_improved": improved,
                "risk_evaluated": evaluated, "risk_passes": bool(evaluated and passes)}
    frame = {"type": "model_request", "id": 0,
             "messages": [{"role": "user", "content": json.dumps(evidence)}],
             "max_tokens": 64, "enable_thinking": False, "response_format": {"type": "json_object"}}
    reply = instance.answer(frame)
    assert reply["response"]["choices"][0]["finish_reason"] == "stop"
    assert len(instance.calls) == 1
    selection = json.loads(reply["response"]["choices"][0]["message"]["content"])["selection"]
    assert selection == instance.stub_advice
    assert instance.test_host_diagnostics["max_tokens"] == 64
    return selection


def main():
    source = HERE.parents[1] / "tools/verify_contest_sdk.py"
    original = ast.parse(source.read_text(encoding="utf-8"))
    derived = ast.parse((HERE / "evidence_host.py").read_text(encoding="utf-8"))
    names = ("json_line", "digest", "read_rows", "worker", "worker_command", "write_message", "listen",
             "receive", "artifact_receipt", "local_metrics", "predict", "assert_continuation")
    assert all(same_function(original, derived, name) for name in names)
    def method(tree, name):
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LocalHost")
        return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    for name in ("upload_reply", "uploaded_files"):
        assert ast.dump(method(original, name), include_attributes=False) == ast.dump(method(derived, name), include_attributes=False)
    assert stub("fixed", iteration=2) == "parent"
    assert stub("fixed", iteration=1, improved=False, evaluated=False) == "candidate"
    assert stub("evidence") == "candidate"
    assert stub("evidence", improved=False) == "parent"
    assert stub("evidence", evaluated=False) == "parent"
    assert stub("evidence", passes=False) == "parent"
    rows = [{"answer": 0.} for _ in range(20)]
    parent, candidate = regression([10.]*20), regression([9.]*20)
    declared = {"evaluated": True, "passes": True, "guard": "near_failure_overestimate_p90", "support": 20,
                "near_failure_limit": 120., "parent_p90": 10., "candidate_p90": 9.}
    result = host.independently_check_risk("B", rows, parent, candidate, declared,
        host.local_metrics("B", rows, parent), host.local_metrics("B", rows, candidate))
    assert result["evaluated"] and result["passes"]
    declared19 = {"evaluated": False, "passes": True, "guard": "near_failure_overestimate_p90", "support": 19, "near_failure_limit": 120.}
    assert not host.independently_check_risk("B", rows[:19], parent[:19], candidate[:19], declared19, {}, {})["evaluated"]
    rows_c = rows + [{"answer": 1000.}]
    parent_c, candidate_c = regression([10.]*20+[1005.]), regression([9.]*20+[1040.])
    declared_c = dict(declared, near_failure_limit=30.)
    c_result = host.independently_check_risk("C", rows_c, parent_c, candidate_c, declared_c,
        host.local_metrics("C", rows_c, parent_c), host.local_metrics("C", rows_c, candidate_c))
    assert c_result["evaluated"] and not c_result["passes"] and not c_result["nasa"]["passes"]
    rows_a = [{"answer": label} for label in ["a"]*20+["b"]*20]
    def classification(labels):
        return [{"outputs": [{"label": label, "score": 1.}]} for label in labels]
    p_a = classification(["a"]*20+["b"]*20)
    c_a = classification(["a"]*10+["b"]*30)
    declared_a = {"evaluated": True, "passes": False, "guard": "class_recall", "classes": [
        {"class": "a", "support": 20, "parent_recall": 1., "candidate_recall": .5},
        {"class": "b", "support": 20, "parent_recall": 1., "candidate_recall": 1.}]}
    assert not host.independently_check_risk("A", rows_a, p_a, c_a, declared_a, {}, {})["passes"]
    altered = dict(declared, candidate_p90=8.)
    try:
        host.independently_check_risk("B", rows, parent, candidate, altered, {}, {})
    except RuntimeError:
        pass
    else:
        raise AssertionError("incorrect production risk evidence was accepted")
    report = {"verified": True, "scope": "synthetic advice/risk checks and AST preservation; no training",
              "fixed_round2_parent": True, "evidence_positive_branch": True,
              "evidence_parent_on_no_gain_no_support_bad_risk": True,
              "independent_A_recall_B_C_tail_C_NASA": True, "mismatched_evidence_rejected": True,
              "unchanged_functions": list(names), "upload_methods_unchanged": True,
              "host_sha256": hashlib.sha256((HERE / "evidence_host.py").read_bytes()).hexdigest(),
              "original_host_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "official_data_reads": 0, "training_runs": 0, "real_model_calls": 0, "platform_calls": 0}
    destination = HERE / "host_synthetic_verification.json"
    if destination.exists():
        raise ValueError("do not overwrite the first synthetic verification")
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
