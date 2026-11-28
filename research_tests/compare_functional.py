"""Independent comparison of complete selected predictions and parent chains."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def measure(p, y, mask=None):
    if mask is not None:
        p, y = p[mask], y[mask]
    e = p - y
    near = y <= 120.
    return {"rows": len(y), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "near_support": int(near.sum()), "near_p90": float(np.quantile(np.maximum(e[near], 0.), .9))}


def main(args):
    nr, cr = args.native.resolve(), args.research.resolve()
    native, challenge = (load(root / "03_functional_verification.json") for root in (nr, cr))
    assert native["stub"] == challenge["stub"] == "evidence"
    n, c = native["datasets"]["B"], challenge["datasets"]["B"]
    comparisons = []
    with np.load(nr / "02_full_independent_predictions.npz", allow_pickle=False) as pn, np.load(cr / "02_full_independent_predictions.npz", allow_pickle=False) as pc:
        y, mask = pc["B_truth"], pc["B_35Hz_mask"]
        assert np.array_equal(y, pn["B_truth"]) and np.array_equal(mask, pn["B_35Hz_mask"])
        previous = None
        for number, (nl, cl) in enumerate(zip(n["lineage"], c["lineage"]), 1):
            prefix = "B_round_" + str(number)
            parent, candidate, selected = (pc[prefix + "_" + part] for part in ("parent", "candidate", "selected"))
            baseline = pn[prefix + "_selected"]
            before, after = measure(parent, y), measure(candidate, y)
            allowed = before["rmse"] - after["rmse"] > 1e-9 and after["near_support"] >= 20 and after["near_p90"] <= math.nextafter(before["near_p90"], math.inf)
            assert allowed == (cl["model_recommendation"] == "candidate")
            assert allowed == (cl["selection"] == "promote_candidate")
            expected = candidate if allowed else parent
            assert np.array_equal(selected, expected)
            assert cl["candidate_sha256"] == cl["selected_sha256"] if allowed else cl["parent_sha256"] == cl["selected_sha256"]
            if previous is not None:
                assert np.array_equal(parent, previous)
                assert cl["parent_sha256"] == c["lineage"][number - 2]["selected_sha256"]
            if cl["parent_forest_sha256"] is not None:
                assert cl["parent_forest_sha256"] == cl["candidate_forest_sha256"]
                assert cl["candidate_forest_trees"] == 220 and not cl["new_forest_fitted"]
            assert cl["candidate_bytes"] < 16 * 1024 * 1024
            assert cl["final_steps"] > cl["initial_steps"]
            selected_delta = selected - baseline
            comparisons.append({"round": number, "new_forest_fitted": cl["new_forest_fitted"],
                "selection": cl["selection"], "forest_in_selected": cl["selected_forest_sha256"] is not None,
                "selected_forest_sha256": cl["selected_forest_sha256"],
                "same_parent_as_native": nl["parent_sha256"] == cl["parent_sha256"],
                "selected_changed_rows_vs_native": int(np.count_nonzero(selected_delta)),
                "selected_max_abs_difference_vs_native": float(np.max(np.abs(selected_delta))),
                "native_selected": measure(baseline, y), "research_selected": measure(selected, y),
                "native_selected_35Hz": measure(baseline, y, mask), "research_selected_35Hz": measure(selected, y, mask),
                "candidate": after, "parent": before})
            previous = selected
    fitted = sum(row["new_forest_fitted"] for row in c["lineage"])
    adopted = sum(row["new_forest_fitted"] and row["selection"] == "promote_candidate" for row in c["lineage"])
    inherited_rounds = [row["round"] for row in c["lineage"] if row["parent_forest_sha256"] is not None]
    selected_changed = any(row["selected_changed_rows_vs_native"] > 0 for row in comparisons)
    assert fitted <= 1 and adopted <= 1
    def resources(value):
        observed = value["resource_observations"]
        rounds = value["verification"]["rounds"]
        diags = [row["test_host_diagnostics"] for row in rounds]
        return {"whole_functional_wall_seconds": observed["wall_seconds"],
            "all_child_cpu_seconds": observed["all_child_cpu_seconds"],
            "runtime_reported_training_wall_seconds": sum(row["finish_record"]["configuration"]["training_seconds"] for row in rounds),
            "extra_test_parent_verification_wall_seconds": sum(row["extra_parent_verification_wall_seconds"] for row in diags),
            "extra_test_parent_verification_child_cpu_seconds": sum(row["extra_parent_verification_child_cpu_seconds"] for row in diags),
            "stub_calls": len(diags), "request_message_text_utf8_bytes": sum(row["request_message_text_utf8_bytes"] for row in diags),
            "response_text_utf8_bytes": sum(row["response_text_utf8_bytes"] for row in diags),
            "sum_output_token_caps": sum(row["max_tokens"] for row in diags), "real_model_tokens": None,
            "gpu_seconds_used": observed["gpu_seconds_used"],
            "unique_training_labels": observed["unique_training_labels"], "unique_validation_labels": observed["unique_validation_labels"],
            "training_projection_row_visits": observed["training_projection_row_visits"],
            "extra_forest_training_row_uses": observed["extra_forest_training_row_uses"],
            "new_unique_labels_requested_by_forest": observed["new_unique_labels_requested_by_forest"],
            "platform_resource_accounting": None}
    nres, cres = resources(n), resources(c)
    differences = {key: None if nres[key] is None else cres[key] - nres[key] for key in nres}
    result = {"kind": "new_functional_test_not_reinterpretation_of_archived_experiment", "verified": True,
        "new_forests_fitted": fitted, "new_forests_actually_adopted": adopted, "inherited_forest_rounds": inherited_rounds,
        "selected_predictions_changed_vs_native": selected_changed,
        "eligible_for_optional_research_packaging": bool(adopted and selected_changed and inherited_rounds),
        "comparisons": comparisons, "native_local_resource_observations": nres, "research_local_resource_observations": cres,
        "local_resource_differences": differences,
        "resource_scope": "UTF8 bytes are not tokens. Child CPU/wall and row uses are local workload observations, not platform billing. Extra parent verification is already included in whole-process totals, not additive.",
        "formal_platform_score": None, "real_Qwen_calls": 0, "platform_runs": 0}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("comparisons",)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
