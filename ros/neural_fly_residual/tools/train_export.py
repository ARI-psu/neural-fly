#!/usr/bin/env python3
"""Train the AM960 representation offline and export a ROS-ready fixed linear head."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
TRAINER = Path(__file__).with_name("train_representation.py")
ARTIFACT = PACKAGE / "models/am960_fixed_3hz.npz"
sys.path[:0] = [str(PACKAGE / "src"), str(ROOT)]
import am960_data
import mlmodel
from neural_fly_residual.model import FEATURES, LAYER_SIZES, SCHEMA_VERSION, ResidualModel, canonical_quaternion


def export(metrics, checkpoint, output):
    torch.set_num_threads(1)
    manifest = am960_data.DEFAULT_DATA / "manifest.json"
    manifest_hash = am960_data.sha256(manifest)
    if metrics["dataset_manifest_sha256"] != manifest_hash:
        raise ValueError("The source run used a different AM960 data manifest")
    if metrics["target_unit"] != "m/s²" or metrics["mass_kg"] is not None:
        raise ValueError("The publisher requires an acceleration-residual checkpoint")
    model = mlmodel.load_model(checkpoint.stem, str(checkpoint.parent) + "/")
    if (model.options["dim_x"], model.options["dim_y"], model.options["dim_a"]) != (13, 3, 3):
        raise ValueError("Expected the AM960 velocity/quaternion/six-PWM representation")

    flights = am960_data.load_split("train", arm_motion="fixed")
    cutoff = metrics.get("label_lowpass_hz")
    if cutoff is not None:
        flights = [am960_data.lowpass_residual(flight, cutoff) for flight in flights]
    if not flights:
        raise ValueError("No fixed-arm training flights for calibration")
    ids = [f.meta["trajectory"] for f in flights]
    if not set(ids) <= metrics["trajectories_and_sample_counts"]["train"].keys():
        raise ValueError("Calibration must use only trajectories in the source training split")
    x = np.concatenate([flight.X for flight in flights])
    if np.any(x[:, 6] > 0):
        raise ValueError("This checkpoint must be trained with nonpositive-w AM960 quaternions")
    x[:, 3:7] = np.stack([canonical_quaternion(q) for q in x[:, 3:7]])
    y = np.concatenate([flight.Y for flight in flights])
    with torch.inference_mode():
        basis = model.phi(torch.from_numpy(x)).numpy()
    a, _, rank, singular_values = np.linalg.lstsq(basis, y, rcond=None)
    if rank != model.options["dim_a"]:
        raise ValueError("Rank-deficient Neural-Fly basis on the deployment calibration set")
    original_norm = float(np.linalg.norm(a))
    head_limit = float(model.options["gamma"])
    if not (np.isfinite(head_limit) and head_limit > 0):
        raise ValueError("Expected a positive coefficient norm bound in the source checkpoint")
    if original_norm > head_limit:
        a *= head_limit / original_norm

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "unit": "m/s^2",
        "frame_convention": "ENU/FLU",
        "features": FEATURES,
        "pwm_scale": 1000,
        "quaternion_hemisphere": "w_nonpositive",
        "upstream_commit": metrics["upstream_commit"],
        "checkpoint_name": checkpoint.name,
        "checkpoint_sha256": am960_data.sha256(checkpoint),
        "source_manifest_sha256": manifest_hash,
        "training_seed": metrics["seed"],
        "training_domains": {key: len(values["trajectories"]) for key, values in metrics["training_domains"].items()},
        "label_lowpass_hz": cutoff,
        "calibration_arm_profile": "fixed",
        "calibration_trajectories": ids,
        "calibration_samples": len(x),
        "calibration_basis_condition": float(singular_values[0] / singular_values[-1]),
        "unclamped_coefficient_norm": original_norm,
        "coefficient_norm_cap": head_limit,
        "deployed_coefficient_norm": float(np.linalg.norm(a)),
    }
    lower = x.min(axis=0)
    lower[6] = -1.0  # A normalized identity quaternion is in the calibrated hemisphere.
    fields = {"metadata": json.dumps(metadata, sort_keys=True, allow_nan=False),
              "coefficients": a, "feature_lower": lower, "feature_upper": x.max(axis=0)}
    state = model.phi.state_dict()
    for i in range(1, len(LAYER_SIZES)):
        fields[f"weight{i}"] = state[f"fc{i}.weight"].numpy()
        fields[f"bias{i}"] = state[f"fc{i}.bias"].numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "model.npz"
        np.savez_compressed(staged, **fields)
        exported = ResidualModel(staged)
        np.testing.assert_allclose(exported.predict(x), basis @ a, rtol=1e-11, atol=1e-12)
        staged.replace(output)
    print(f"Exported {output} from {len(ids)} fixed-arm training flights, {len(x)} samples, ||A||F={np.linalg.norm(a):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Existing training run to export, or a new run path with --train")
    parser.add_argument("--train", action="store_true", help="Run the 3 Hz four-domain upstream notebook first")
    parser.add_argument("--checkpoint", type=Path, help="Override the source run's selected PyTorch checkpoint")
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    run = args.run.resolve() if args.run is not None else None
    if args.train:
        if run is None or run.exists() or args.checkpoint is not None:
            parser.error("--train needs a new --run path and uses the notebook's selected checkpoint")
        env = {**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"}
        with TemporaryDirectory(prefix="nf-matplotlib-") as cache:
            env.setdefault("MPLCONFIGDIR", cache)
            subprocess.run([sys.executable, str(TRAINER), "--output", str(run)], check=True, cwd=ROOT, env=env)

    metadata_path = CHECKPOINT_DIR / "metadata.json" if run is None else run / "metrics.json"
    model_dir = CHECKPOINT_DIR if run is None else run / "models"
    metrics = json.loads(metadata_path.read_text())
    checkpoint = args.checkpoint
    if checkpoint is None:
        selected = metrics["checkpoint_epoch_suffix"]
        candidates = sorted(model_dir.glob(f"*-epoch-{selected}.pth"))
        if len(candidates) != 1:
            parser.error("Expected one checkpoint at the selected epoch; specify --checkpoint")
        checkpoint = candidates[0]
    output = args.output.resolve()
    if output.suffix != ".npz":
        parser.error("--output must end in .npz")
    export(metrics, checkpoint.resolve(), output)


if __name__ == "__main__":
    main()
