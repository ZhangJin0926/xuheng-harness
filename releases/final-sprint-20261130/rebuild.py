"""Rebuild the frozen sprint source tree from the authorized B13a release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
from rebuild_from_official import apply_patch


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_files(files: dict[str, bytes], expected: dict[str, str]) -> None:
    if files.keys() != expected.keys():
        raise ValueError("Source file inventory differs from the frozen release")
    for path, content in files.items():
        if digest(content) != expected[path]:
            raise ValueError(f"Source SHA-256 mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--base-zip", type=Path, help="Verified B13a source.zip")
    inputs.add_argument("--downloads", type=Path, help="Authorized official archives")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Output must be a new directory")
    release = json.loads((HERE / "RELEASE.json").read_text(encoding="utf-8"))
    parent = json.loads((REPO / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))
    expected_base = parent["frozen_zip_all_files_sha256"]
    if args.base_zip is not None:
        if digest(args.base_zip.read_bytes()) != release["base_source_archive_sha256"]:
            raise ValueError("Wrong B13a source archive")
        with ZipFile(args.base_zip) as archive:
            files = {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}
    else:
        with TemporaryDirectory(prefix="xuheng-b13a-") as temporary:
            base = Path(temporary) / "base"
            subprocess.run(
                [sys.executable, str(REPO / "tools/rebuild_from_official.py"),
                 "--downloads", str(args.downloads.resolve()), "--output", str(base)],
                check=True,
            )
            files = {n: (base / n).read_bytes() for n in expected_base}
    validate_files(files, expected_base)
    for name, rel in release["patches"].items():
        files[name] = apply_patch(files[name], (HERE / rel).read_bytes())
    for name, rel in release["copies"].items():
        files[name] = (HERE / rel).read_bytes()
    for name in release["overlay_paths"]:
        files["overlay/" + name] = files[name]
    validate_files(files, release["final_file_sha256"])
    output.mkdir(parents=True)
    for name, content in files.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    print(json.dumps({"verified_files": len(files), "all_source_bytes_match": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
