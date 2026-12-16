"""Predict Caco-2 permeability and write a CSV/SDF pair."""
import argparse
from collections import Counter
import csv
import errno
from functools import lru_cache
import hashlib
from itertools import count
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory, TemporaryFile

import joblib
import numpy
import sklearn
from rdkit import rdBase

from chemistry import MAX_BYTES, export_files, export_layout, parse
from modeling import FEATURE_VERSION, FIELDS, score

MODEL_DIR = Path(__file__).resolve().parent / "model"


@lru_cache(maxsize=1)
def load_model():
    manifest = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    installed = {
        "rdkit": rdBase.rdkitVersion, "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
        "features": FEATURE_VERSION,
    }
    mismatches = [f"{name} {actual} (expected {manifest['software'][name]})"
                  for name, actual in installed.items() if actual != manifest["software"][name]]
    if sys.version_info[:2] != (3, 11):
        mismatches.append("Python 3.11 is required")
    if mismatches:
        raise ValueError("Install the release environment. " + ", ".join(mismatches))

    digest = hashlib.sha256()
    with TemporaryFile() as assembled:
        for name in manifest["parts"]:
            with (MODEL_DIR / name).open("rb") as part:
                while block := part.read(1024 ** 2):
                    digest.update(block)
                    assembled.write(block)
        if digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Model checksum mismatch. Restore all model parts from the release.")
        assembled.seek(0)
        return manifest["version"], joblib.load(assembled)


def predict(name, data, smiles_column=None):
    records = parse(name, data, smiles_column=smiles_column)
    version, model = load_model()
    return records, score(model, records, version)


def publish_file(source, path):
    try:
        os.link(source, path)
        return
    except OSError as error:
        if error.errno not in {errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV}:
            raise

    # Some mounted volumes support exclusive files but lack hard links.
    with source.open("rb") as stream:
        output = path.open("xb")
        try:
            with output:
                shutil.copyfileobj(stream, output)
        except OSError:
            path.unlink()
            raise


def export_pair(records, rows, directory, stem):
    """Publish completed files under a shared unused name."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rs-caco2-", dir=directory) as stage:
        staged = [Path(stage) / f"predictions.{suffix}" for suffix in ("csv", "sdf")]
        export_files(records, rows, export_layout(records, FIELDS), *staged)
        for attempt in count(1):
            basename = stem if attempt == 1 else f"{stem}_{attempt}"
            paths = [directory / f"{basename}.{suffix}" for suffix in ("csv", "sdf")]
            published = []
            try:
                for source, path in zip(staged, paths):
                    publish_file(source, path)
                    published.append(path)
            except FileExistsError:
                for path in published:
                    path.unlink()
                continue
            except OSError:
                for path in published:
                    path.unlink()
                raise
            return paths


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="CSV, SDF, MOL, or SMILES text file")
    cli.add_argument("--output-dir", type=Path, default=Path.cwd(),
                     help="Output directory (default: current working directory)")
    cli.add_argument("--smiles-column", help="Override the SMILES column name in a CSV")
    args = cli.parse_args()
    try:
        with args.input.open("rb") as stream:
            payload = stream.read(MAX_BYTES + 1)
        records, rows = predict(args.input.name, payload, args.smiles_column)
        outputs = export_pair(records, rows, args.output_dir.resolve(), args.input.stem + "_RS_caco2")
    except (ValueError, OSError, RuntimeError, csv.Error) as error:
        cli.exit(1, f"Prediction failed: {error}\n")
    summary = Counter(row["status"] for row in rows)
    print(f"{len(rows)} rows | {summary['predicted']} in domain | "
          f"{summary['review_required']} review | {summary['invalid']} invalid")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
