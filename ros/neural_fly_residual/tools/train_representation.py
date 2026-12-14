#!/usr/bin/env python3
"""Train the representation used by the AM960 ROS deployment."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "training-and-validation.ipynb"
UPSTREAM_COMMIT = "0ed50246b1f1db194e8f0726749351636d3501bf"
PROFILES = ("fixed", "slow", "medium", "fast")
LABEL_LOWPASS_HZ = 3.0
SEED = 7

sys.path.insert(0, str(ROOT))
import am960_data
from utils import SubDataset


def load_flights(manifest):
    profiles_by_flight = {(row["split"], row["trajectory"]): row["arm_profile"]
                          for row in manifest["episodes"]}
    domains = {profile: i for i, profile in enumerate(PROFILES)}
    flights = {"train": [], "test": []}
    for split in flights:
        for flight in am960_data.load_split(split):
            boundary = min(1000, len(flight.X) // 2) if split == "test" else None
            filtered = am960_data.lowpass_residual(flight, LABEL_LOWPASS_HZ, split_at=boundary)
            profile = profiles_by_flight[split, flight.meta["trajectory"]]
            flights[split].append(filtered._replace(C=domains[profile], meta={**filtered.meta, "arm_profile": profile}))
    return flights


def fit_notebook(flights, output):
    groups = [[flight for flight in flights["train"] if flight.C == domain] for domain in range(len(PROFILES))]
    if any(not group for group in groups):
        raise ValueError("Training data must include all four arm-motion profiles")
    data = [SubDataset(np.concatenate([flight.X for flight in group]),
                       np.concatenate([flight.Y for flight in group]), domain, {})
            for domain, group in enumerate(groups)]
    namespace = {
        "__name__": "__main__",
        "NUM_WORKERS": 0,
        "dim_a": 3,
        "features": ["v", "q", "pwm"],
        "modelname": "am960-official-arm-domains_dim-a-3_v-q-pwm",
        "Data": data,
        "TestData": flights["test"],
    }
    cells = json.loads(SOURCE.read_text())["cells"]
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    original_dir = Path.cwd()
    with TemporaryDirectory(prefix="neural-fly-am960-") as directory:
        work = Path(directory)
        (work / "models").symlink_to(output / "models", target_is_directory=True)
        os.chdir(work)
        try:
            # Run imports, options, loaders, optimization and checkpoint selection from the notebook.
            for index in (3, 10, 11, 14, 17, 18, 20, 22):
                code = compile("".join(cells[index]["source"]), f"{SOURCE.name}:cell-{index}", "exec")
                exec(code, namespace)
        finally:
            os.chdir(original_dir)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New training run directory")
    output = parser.parse_args().output.resolve()
    manifest_path = am960_data.DEFAULT_DATA / "manifest.json"
    flights = load_flights(json.loads(manifest_path.read_text()))
    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    result = fit_notebook(flights, output)
    losses = np.array([result["Loss_f"], result["Loss_c"]])
    if losses.shape != (2, 1000) or not np.isfinite(losses).all() or not np.any(losses[1] > 0):
        raise RuntimeError("The four-domain training run produced invalid losses")
    metrics = {
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_notebook_sha256": am960_data.sha256(SOURCE),
        "dataset_manifest_sha256": am960_data.sha256(manifest_path),
        "seed": SEED,
        "target_unit": "m/s²",
        "mass_kg": None,
        "label_lowpass_hz": LABEL_LOWPASS_HZ,
        "checkpoint_epoch_suffix": result["stopping_epoch"],
        "trajectories_and_sample_counts": {
            split: {flight.meta["trajectory"]: len(flight.X) for flight in group} for split, group in flights.items()
        },
        "training_domains": {
            profile: {"trajectories": [flight.meta["trajectory"] for flight in flights["train"] if flight.C == domain]}
            for domain, profile in enumerate(PROFILES)
        },
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
