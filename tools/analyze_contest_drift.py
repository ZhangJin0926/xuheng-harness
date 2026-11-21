"""Compare public feature distributions using train-anchored PSI bins."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

PACKS = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
SAMPLE_LIMIT = 4096


def collect(path, flatten, seed, paths=None):
    """Uniformly sample the stream using bounded memory and a repeatable seed."""
    rng = np.random.default_rng(seed)
    reservoir = []
    count = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            count += 1
            slot = count - 1 if count <= SAMPLE_LIMIT else int(rng.integers(0, count))
            if slot >= SAMPLE_LIMIT:
                continue
            row = json.loads(line)
            feature_paths, values = flatten(row["inputs"])
            if paths is None:
                paths = feature_paths
            if feature_paths != paths or not np.all(np.isfinite(values)):
                raise ValueError(f"Incompatible sampled feature paths in {path.name}")
            if slot < len(reservoir):
                reservoir[slot] = values
            else:
                reservoir.append(values)
    if not reservoir:
        raise ValueError(f"No public features found in {path.name}")
    return paths, np.asarray(reservoir, dtype=np.float64), count


def psi(reference, observed):
    # Ten quantile bins fitted only on the supplied training features.
    cuts = np.unique(np.quantile(reference, np.arange(1, 10) / 10))
    if reference.min() == reference.max():
        value = float(reference[0])
        delta = max(abs(value), 1.0) * 1e-9
        cuts = [value - delta, value + delta]
    frequency = []
    for values in (reference, observed):
        bins = np.searchsorted(cuts, values, side="right")
        counts = np.bincount(bins, minlength=len(cuts) + 1).astype(np.float64) + 0.5
        frequency.append(counts / counts.sum())
    base, target = frequency
    return float(np.sum((target - base) * np.log(target / base)))


def compare(data_root, dataset_key):
    public = data_root / f"contest_{dataset_key.lower()}" / PACKS[dataset_key] / "public"
    flatten = import_module(f"contest_baselines.{dataset_key}.data").flatten
    paths, train, training_rows = collect(public / "train.jsonl", flatten, 42)
    _, validation, validation_rows = collect(public / "validation.jsonl", flatten, 43, paths)
    measurements = [
        {"feature": path, "psi": psi(train[:, index], validation[:, index])}
        for index, path in enumerate(paths)
    ]
    return {
        "training_rows": training_rows, "validation_rows": validation_rows,
        "reference_feature_rows": len(train), "observed_feature_rows": len(validation),
        "features": len(paths),
        "features_by_psi": sorted(measurements, key=lambda row: row["psi"], reverse=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ENGINE / "data")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = {
        "scope": "Public input feature comparison only. No labels, time-drift claim, score or training decision.",
        "method": "PSI; training quantiles; fixed-seed feature sampling; half-count smoothing",
        "datasets": {key: compare(arguments.data_root, key) for key in PACKS},
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                encoding="utf-8")
    print(f"Recorded public feature comparisons for {', '.join(PACKS)}.")


if __name__ == "__main__":
    main()
