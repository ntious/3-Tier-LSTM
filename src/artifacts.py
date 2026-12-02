"""Save an inference bundle and audit information for each research run."""
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def save_bundle(directory, model, scaler, feature_names, labels):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory / "model.keras")
    joblib.dump(scaler, directory / "scaler.joblib")
    write_json(directory / "schema.json", {
        "feature_names": list(feature_names), "labels": labels, "threshold": 0.5,
    })


def run_manifest(cfg, data_path, splits):
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "config": cfg,
        "data_file": str(Path(data_path).resolve()),
        "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "packages": {dist.metadata["Name"]: dist.version
                     for dist in importlib.metadata.distributions() if dist.metadata["Name"]},
        "split_row_positions": {name: [int(i) for i in indices]
                                for name, indices in splits.items()},
    }
