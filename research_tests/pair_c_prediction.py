"""ABBA same-checkpoint full C prediction: existing NumPy versus native kernel."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from contest_baselines.C import model as model_api
from contest_baselines.C.data import flatten
from contest_baselines.C.residual import residual_adjustment as reference
from contest_baselines.C.native_prediction import adjustment as compiled
from evo_engine.contest_model import predict_inputs
from evo_engine.prediction_features import feature_flattener


def measured(function):
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    result = function()
    return result, {"process_cpu_seconds": time.process_time() - start_cpu, "wall_seconds": time.perf_counter() - start_wall}


def main():
    checkpoint = Path("/local/checkpoint.npz")
    validation = Path("/public/validation.jsonl")
    output = Path("/result/C同权重全量配对.json")
    assert not output.exists()
    assert model_api.residual_adjustment is compiled, "actual image did not load C native kernel"
    model = model_api.Model.load(checkpoint)
    assert "bounded_residual" in model.meta
    with validation.open(encoding="utf-8") as file:
        cases = [json.loads(line)["inputs"] for line in file if line.strip()]
    flattener = feature_flattener(model.meta["paths"], flatten)
    matrix = np.array([flattener(case)[1] for case in cases], dtype=np.float64)
    assert len(cases) == 23049
    def individuals():
        return np.array([predict_inputs("C", checkpoint, case)["value"] for case in cases])
    exact, records = {}, []
    try:
        for name, function in (("numpy_reference", reference), ("compiled", compiled), ("compiled", compiled), ("numpy_reference", reference)):
            model_api.residual_adjustment = function
            for case in cases[:5]:
                predict_inputs("C", checkpoint, case)
            model.predict(matrix[:5])
            for mode, call in (("individual_sdk_prediction", individuals), ("batch_validation_prediction", lambda: model.predict(matrix))):
                predictions, timing = measured(call)
                if mode in exact:
                    assert np.array_equal(predictions, exact[mode]), (name, mode)
                else:
                    exact[mode] = predictions.copy()
                records.append({"backend": name, "entry": mode, "sha256": hashlib.sha256(predictions.tobytes()).hexdigest(), **timing})
    finally:
        model_api.residual_adjustment = compiled
    medians = [{"backend": name, "entry": mode,
                **{field: statistics.median(row[field] for row in records if row["backend"] == name and row["entry"] == mode)
                   for field in ("wall_seconds", "process_cpu_seconds")}}
               for name in ("numpy_reference", "compiled") for mode in exact]
    result = {"verified": True, "rows": len(cases), "same_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        "reference_module": reference.__module__, "compiled_module": compiled.__module__,
        "actual_image_initially_used_compiled": True, "order": ["numpy_reference", "compiled", "compiled", "numpy_reference"],
        "full_predictions_byte_equal_per_entry": True,
        "mode_hashes": {mode: hashlib.sha256(value.tobytes()).hexdigest() for mode, value in exact.items()},
        "runs": records, "medians": medians,
        "scope": "Local alternating same-weight prediction entry benchmark, not whole-round speedup or formal resource score. Scalar versus batch baseline rounding is preserved, not required to be byte-equal to each other.",
        "training_calls": 0, "real_model_calls": 0, "platform_calls": 0, "formal_platform_resources": None}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"verified": True, "rows": len(cases), "medians": medians, "mode_hashes": result["mode_hashes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
