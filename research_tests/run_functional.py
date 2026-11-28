"""Local SDK functional runner with a selected TEST-SIDE recommendation rule.

Runtime modules and model calls are never modified. Complete independent outputs
and checkpoint-lineage summaries are captured outside the runtime package.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
try:
    import resource
except ImportError:
    resource = None

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(source):
    return {path.relative_to(source).as_posix(): sha(path) for path in sorted(source.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts}


def dump(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def cpu():
    if resource is None:
        return None
    times = resource.getrusage(resource.RUSAGE_CHILDREN)
    return times.ru_utime + times.ru_stime


def subtract(end, start):
    return None if end is None or start is None else end - start


def main(args):
    output, source, data_root = args.output.resolve(), args.source.resolve(), args.data_root.resolve()
    if output.exists():
        raise ValueError("new output directory required")
    output.mkdir(parents=True)
    os.environ["TEST_HARNESS_SOURCE"] = str(source)
    os.environ["TEST_STUB_MODE"] = args.stub
    host_file = HERE / "testing/evidence_host.py"
    inputs = {"driver": sha(Path(__file__)), "test_host": sha(host_file),
              "preregistration": sha(HERE / "00_组合验证方案.md")}
    source_fingerprints = hashes(source)
    dump(output / "00_locked_inputs.json", {"source": str(source), "source_sha256": source_fingerprints,
        "test_inputs_sha256": inputs, "datasets": args.datasets, "rounds_per_dataset": 10, "stub": args.stub,
        "using_installed_image_entry": os.environ.get("VERIFY_INSTALLED_HARNESS") == "1",
        "scope": "Test-side recommendation intervention; unchanged runtime and production guards. Not a real Qwen response or platform score."})
    spec = importlib.util.spec_from_file_location("functional_test_host", host_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ENGINE = Path("/app") if module.INSTALLED else source
    os.environ["TEST_HARNESS_SOURCE"] = str(module.ENGINE)
    module.STUB_MODE = args.stub
    original_predict = module.predict
    cache, calls = {}, []

    def captured(key, receipt, directory, rows):
        t0, c0 = perf_counter(), cpu()
        responses = original_predict(key, receipt, directory, rows)
        calls.append({"dataset": key, "rows": len(rows), "wall_seconds": perf_counter() - t0,
                      "child_cpu_seconds": subtract(cpu(), c0), "artifact_id": receipt["artifact_id"]})
        if key == "A":
            values = np.array([[part["score"] for part in response["outputs"]] for response in responses])
        else:
            values = np.array([response["outputs"]["value"] for response in responses])
        name = (key, receipt["artifact_id"])
        if len(rows) > 2:
            with np.load(directory / "checkpoint.npz", allow_pickle=False) as checkpoint:
                meta = json.loads(str(checkpoint["metadata"]))
                payload = meta.get("bounded_forest")
            cache[name] = {"values": values, "checkpoint_sha256": module.digest((directory / "checkpoint.npz").read_bytes()),
                "checkpoint_bytes": (directory / "checkpoint.npz").stat().st_size, "local_checkpoint_path": directory / "checkpoint.npz",
                "forest_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() if payload is not None else None,
                "forest_trees": len(payload["trees"]) if payload else 0,
                "steps": meta["steps"], "epochs": meta["epochs"]}
        elif name in cache:
            assert np.array_equal(values, cache[name]["values"][:len(rows)]), "streamed output differs from full independent entry"
        return responses

    module.predict = captured
    results, arrays, lineage, sources = {}, {}, {}, {}
    run_start, run_cpu = perf_counter(), cpu()
    # Use the container's local temporary volume, matching the original verifier.
    # A Windows bind-mounted checkpoint directory distorts per-sample file-stat
    # costs and is not the platform's mounted local working volume.
    with TemporaryDirectory(prefix="functional-sdk-") as temporary:
        root = Path(temporary)
        for key in args.datasets:
            logs, dataset_root = output / key, root / key
            logs.mkdir(); dataset_root.mkdir()
            begin, begin_cpu = perf_counter(), cpu()
            result = module.run_dataset(key, dataset_root, logs, data_root, 10)
            dataset_calls = [call for call in calls if call["dataset"] == key]
            bundle_name, _, _, _ = module.DATASETS[key]
            bundle = data_root / f"contest_{key.lower()}" / bundle_name
            for relative in ("public/train.jsonl", "public/validation.jsonl", "checkpoint.npz", "baseline-info.json"):
                path = bundle / relative
                sources[str(path)] = sha(path)
            validation_rows = module.read_rows(bundle / "public/validation.jsonl")
            if key == "B":
                arrays[key + "_truth"] = np.array([row["answer"] for row in validation_rows], dtype=float)
                arrays[key + "_35Hz_mask"] = np.array(["/35Hz12kN/" in row.get("meta", {}).get("source", "") for row in validation_rows])
            steps = []
            previous_id = f"official-public-baseline-{key}"
            for row in result["rounds"]:
                number = row["round_index"]
                candidate_id = f"offline-{key}-candidate-{number}"
                parent = cache[key, previous_id]
                candidate = cache[key, candidate_id]
                selected_id = candidate_id if row["selection"] == "promote_candidate" else previous_id
                selected = cache[key, selected_id]
                assert parent["checkpoint_sha256"] == row["parent_checkpoint_sha256"]
                assert candidate["checkpoint_sha256"] == row["candidate_checkpoint_sha256"]
                assert selected["checkpoint_sha256"] == row["selected_checkpoint_sha256"]
                if key == "B" and parent["forest_sha256"] is not None:
                    assert parent["forest_sha256"] == candidate["forest_sha256"], "inherited forest changed"
                    assert candidate["forest_trees"] == 220
                for label, item in (("parent", parent), ("candidate", candidate), ("selected", selected)):
                    arrays[f"{key}_round_{number}_{label}"] = item["values"].copy()
                config = row["finish_record"]["configuration"]
                changed = candidate["values"] != parent["values"]
                step = {"round": number, "parent_sha256": parent["checkpoint_sha256"],
                    "candidate_sha256": candidate["checkpoint_sha256"], "selected_sha256": selected["checkpoint_sha256"],
                    "selection": row["selection"], "parent_forest_sha256": parent["forest_sha256"],
                    "candidate_forest_sha256": candidate["forest_sha256"], "selected_forest_sha256": selected["forest_sha256"],
                    "candidate_forest_trees": candidate["forest_trees"], "candidate_bytes": candidate["checkpoint_bytes"],
                    "initial_steps": parent["steps"], "final_steps": candidate["steps"],
                    "new_forest_fitted": config.get("b_forest_attempted", False),
                    "forest_reason": config.get("b_forest_action_reason"),
                    "candidate_changed_elements_vs_parent": int(np.count_nonzero(changed)),
                    "selected_changed_elements_vs_parent": int(np.count_nonzero(selected["values"] != parent["values"])),
                    "candidate_max_abs_change_vs_parent": float(np.max(np.abs(candidate["values"] - parent["values"]))),
                    "risk": config["validation_risk"], "model_recommendation": config["model_recommendation"],
                    "test_host": row.get("test_host_diagnostics", {})}
                steps.append(step)
                previous_id = selected_id
            if key == "C":
                retained = output / "local_selected_models" / key
                retained.mkdir(parents=True)
                retained_checkpoint = retained / "checkpoint.npz"
                retained_checkpoint.write_bytes(cache[key, previous_id]["local_checkpoint_path"].read_bytes())
                assert module.digest(retained_checkpoint.read_bytes()) == steps[-1]["selected_sha256"]
            lineage[key] = steps
            results[key] = {"verification": result, "lineage": steps,
                "resource_observations": {"wall_seconds": perf_counter() - begin,
                    "all_child_cpu_seconds": subtract(cpu(), begin_cpu), "independent_prediction_calls": dataset_calls,
                    "local_stub_calls": len(result["rounds"]), "real_model_token_usage": None,
                    "unique_training_labels": result["public_training_samples"], "unique_validation_labels": result["public_validation_samples"],
                    "training_projection_row_visits": result["public_training_samples"] * 10,
                    "extra_forest_training_row_uses": result["public_training_samples"] * sum(step["new_forest_fitted"] for step in steps),
                    "new_unique_labels_requested_by_forest": 0,
                    "gpu_seconds_used": 0, "platform_resource_accounting": None}}
    np.savez(output / "02_full_independent_predictions.npz", **arrays)
    assert hashes(source) == source_fingerprints
    assert all(sha(Path(path)) == expected for path, expected in sources.items())
    installed_equal = None
    if module.INSTALLED:
        installed_equal = all((Path("/app") / path).is_file() and sha(Path("/app") / path) == expected
                              for path, expected in source_fingerprints.items() if path.endswith(".py")
                              and (path == "contest_submission.py" or path.startswith(("contest_baselines/", "src/evo_engine/"))))
        assert installed_equal, "installed runtime source differs from proposed runtime source"
        sdk_spec = importlib.util.find_spec("contest_harness")
        assert sdk_spec and sdk_spec.submodule_search_locations
        sdk_root = Path(next(iter(sdk_spec.submodule_search_locations)))
        prefix = "vendor/contest-harness-sdk-1.0.4/contest_harness/"
        for path, expected in source_fingerprints.items():
            if path.startswith(prefix) and path.endswith(".py"):
                assert sha(sdk_root / path.removeprefix(prefix)) == expected, "installed SDK source differs"
        assert sha(Path("/app/harness.py")) == source_fingerprints["vendor/contest-harness-sdk-1.0.4/template/harness.py"]
    summary = {"kind": "local_functional_test_side_recommendation", "stub": args.stub, "rounds_per_dataset": 10,
        "using_installed_image_entry": module.INSTALLED, "installed_runtime_python_equal_source": installed_equal,
        "description": "Fixed and evidence stubs are separate experiments; neither is a real Qwen call or platform score.",
        "python": sys.version, "numpy": np.__version__, "wall_seconds": perf_counter() - run_start,
        "all_child_cpu_seconds": subtract(cpu(), run_cpu), "datasets": results,
        "source_sha256_unchanged": True, "public_inputs_sha256_unchanged": True,
        "public_input_hashes": sources, "real_model_calls": 0, "platform_runs": 0,
        "full_predictions_are_local_only_not_for_packaging": True}
    dump(output / "03_functional_verification.json", summary)
    print(json.dumps({"stub": args.stub, "datasets": args.datasets, "using_installed": module.INSTALLED,
        "selections": {key: [row["selection"] for row in value["lineage"]] for key, value in results.items()},
        "new_forests_fitted": {key: sum(row["new_forest_fitted"] for row in value["lineage"]) for key, value in results.items()},
        "wall_seconds": summary["wall_seconds"], "child_cpu_seconds": summary["all_child_cpu_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stub", choices=("fixed", "evidence"), required=True)
    parser.add_argument("--datasets", choices=("B", "ABC"), default="B")
    main(parser.parse_args())
