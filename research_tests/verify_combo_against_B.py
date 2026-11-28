"""Compare the combined normal SDK trajectory with the actual B image suites."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(args):
    combined = load(args.combined / "03_functional_verification.json")
    reference = load(args.reference / "03_functional_verification.json")
    fixed = load(args.fixed / "03_functional_verification.json")
    assert combined["using_installed_image_entry"] and combined["installed_runtime_python_equal_source"]
    assert combined["stub"] == reference["stub"] == "evidence" and fixed["stub"] == "fixed"
    result = {}
    with np.load(args.combined / "02_full_independent_predictions.npz", allow_pickle=False) as candidate, np.load(args.reference / "02_full_independent_predictions.npz", allow_pickle=False) as original:
        for key in "ABC":
            new, old = combined["datasets"][key], reference["datasets"][key]
            assert len(new["lineage"]) == len(old["lineage"]) == 10
            for number, (cn, rn) in enumerate(zip(new["lineage"], old["lineage"]), 1):
                for field in ("parent_sha256", "candidate_sha256", "selected_sha256", "selection", "parent_forest_sha256", "candidate_forest_sha256", "selected_forest_sha256", "candidate_forest_trees", "initial_steps", "final_steps", "new_forest_fitted", "forest_reason", "risk", "model_recommendation"):
                    assert cn[field] == rn[field], (key, number, field)
                for part in ("parent", "candidate", "selected"):
                    name = f"{key}_round_{number}_{part}"
                    assert candidate[name].shape == original[name].shape and candidate[name].dtype == original[name].dtype
                    assert candidate[name].tobytes() == original[name].tobytes(), (key, number, part)
                if number > 1:
                    assert cn["parent_sha256"] == new["lineage"][number - 2]["selected_sha256"]
                if cn["selection"] == "keep_parent":
                    assert cn["selected_sha256"] == cn["parent_sha256"]
                if key == "B" and cn["parent_forest_sha256"]:
                    assert cn["candidate_forest_sha256"] == cn["parent_forest_sha256"] and not cn["new_forest_fitted"]
            final = new["verification"]["rounds"][-1]["selected_metrics"]
            result[key] = {"rounds": 10, "all_30_parent_candidate_selected_arrays_byte_equal": True,
                "all_checkpoint_SHA_optimizer_steps_risks_choices_equal": True,
                "promotions": sum(row["selection"] == "promote_candidate" for row in new["lineage"]),
                "new_forest_adoptions": sum(row["new_forest_fitted"] and row["selection"] == "promote_candidate" for row in new["lineage"]),
                "inherited_forest_rounds": [row["round"] for row in new["lineage"] if row["parent_forest_sha256"]],
                "final_metrics": final,
                "B_reference_local_wall_seconds": old["resource_observations"]["wall_seconds"],
                "combination_local_wall_seconds": new["resource_observations"]["wall_seconds"],
                "B_reference_child_CPU_seconds": old["resource_observations"]["all_child_cpu_seconds"],
                "combination_child_CPU_seconds": new["resource_observations"]["all_child_cpu_seconds"]}
        assert result["B"]["new_forest_adoptions"] == 1 and result["B"]["inherited_forest_rounds"] == list(range(3, 11))
        assert sum(row["new_forest_fitted"] and row["selection"] == "promote_candidate" for row in fixed["datasets"]["B"]["lineage"]) == 0
        for key in "AC":
            assert fixed["datasets"][key]["lineage"][-1]["selected_sha256"] == combined["datasets"][key]["lineage"][-1]["selected_sha256"]
        checkpoint = args.combined / "local_selected_models/C/checkpoint.npz"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == combined["datasets"]["C"]["lineage"][-1]["selected_sha256"].removeprefix("sha256:")
    receipt = {"verified": True, "installed_combination_rounds": 30, "actual_B_image_reference_rounds": 30,
        "mode": "evidence_positive_forest_branch", "results": result,
        "fixed_stub_reference_retains_zero_forest_adoption": True,
        "same_weight_C_full_predictions_equal_all_10_rounds": True,
        "B_and_A_entire_visible_behavior_preserved": True,
        "formal_resource_scores": None, "real_model_calls": 0, "platform_calls": 0,
        "timing_scope": "Whole-process observations from separate complete suites; use same-weight ABBA entry benchmark for controlled C prediction timing, not these totals as a causal speedup."}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
