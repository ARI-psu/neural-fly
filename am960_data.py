"""Export AM960 real flights or load the exported single-condition Neural-Fly data."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

import utils


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/am960-nowind"
RC_OUT = "/uav1/mavros/rc/out"
TARGET = "residual_accel_world_m_s2"
ARM_GROUPS = ("fixed", "moving")


def load_split(split, folder=DEFAULT_DATA, *, arm_motion=None, include_arm=False):
    """Return one official SubDataset per trajectory, with one shared domain ID."""
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split {split}")
    if arm_motion is not None and arm_motion not in ARM_GROUPS:
        raise ValueError(f"Unknown arm motion {arm_motion}")
    folder = Path(folder)
    index = folder / "manifest.json"
    episodes = json.loads(index.read_text())["episodes"] if index.is_file() else []
    motions = {e["trajectory"]: e["arm_motion"] for e in episodes
               if e["split"] == split and "arm_motion" in e}
    path = folder / split
    names = sorted(p.stem for p in path.glob("*.csv"))
    if not names:
        raise ValueError(f"No flight CSVs in {path}")
    if arm_motion is not None:
        if any(name.split("_")[1] not in motions for name in names):
            raise ValueError(f"Missing arm motion annotations in {index}")
        names = [name for name in names if motions[name.split("_")[1]] == arm_motion]
        if not names:
            return []
    flights = utils.load_data(str(path), expnames=names)
    features = ["v", "q", "pwm"]
    if include_arm:
        features.append("arm_q_dq")
    data = utils.format_data(flights, features=features, output=TARGET)
    return [item._replace(C=0, meta={**item.meta, "trajectory": f["trajectory"],
                                    **({"tick": f["tick"].astype(np.intp)} if "tick" in f else {}),
                                    **({"arm_motion": motions[f["trajectory"]]}
                                       if f["trajectory"] in motions else {})})
            for item, f in zip(data, flights, strict=True)]


def lowpass_residual(flight, cutoff_hz, *, split_at=None):
    """Filter residual labels on each continuous interval of a single flight."""
    from scipy.signal import butter, sosfiltfilt

    time = flight.meta["t"]
    dt = np.diff(time)
    edges = np.flatnonzero((np.diff(flight.meta["tick"]) != 1) | (dt > 1.5 * np.median(dt))) + 1
    if split_at is not None:
        edges = np.union1d(edges, [split_at])
    filtered = np.empty_like(flight.Y)
    for start, end in zip(np.r_[0, edges], np.r_[edges, len(time)], strict=True):
        t = time[start:end]
        if len(t) < 16:
            raise ValueError("Each filter segment must contain at least 16 samples")
        grid = np.linspace(t[0], t[-1], len(t))
        sample_hz = (len(t) - 1) / (t[-1] - t[0])
        sos = butter(4, cutoff_hz, fs=sample_hz, output="sos")
        samples = np.column_stack([np.interp(grid, t, axis) for axis in flight.Y[start:end].T])
        smooth = sosfiltfilt(sos, samples, axis=0)
        filtered[start:end] = np.column_stack([np.interp(t, grid, axis) for axis in smooth.T])
    return flight._replace(Y=filtered)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotate_arm_motion(source, destination):
    """Join the recorded collection mode with reference, command and feedback checks."""
    raw_dir = source / "data/realworld_freeflight"
    aligned_dir = source / "outputs/realworld-freeflight-20261207"
    aligned_manifest = aligned_dir / "manifest.json"
    progress_file = raw_dir / "collection_progress.json"
    manifest_file = destination / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    aligned = json.loads(aligned_manifest.read_text())
    progress = json.loads(progress_file.read_text())
    if (sha256(aligned_manifest) != manifest["source_manifest_sha256"]
            or sha256(progress_file) != aligned["collection_manifest_sha256"]):
        raise ValueError("Collection, aligned export and Neural-Fly dataset differ in provenance")
    attempts = {row["attempt_id"]: row for row in progress["attempts"] if row["status"] == "completed"}
    source_episodes = {f"traj{row['trajectory']:03d}": row for row in aligned["episodes"]}

    for episode in manifest["episodes"]:
        trajectory = episode["trajectory"]
        origin = source_episodes[trajectory]
        attempt = attempts[origin["attempt_id"]]
        profile = attempt["arm"]
        if profile not in ("fixed", "slow", "medium", "fast"):
            raise ValueError(f"{trajectory}: unknown collection arm profile {profile}")
        if episode["split"] != origin["split"] or attempt["split"] != origin["split"]:
            raise ValueError(f"{trajectory}: mismatched split")
        motion = "fixed" if profile == "fixed" else "moving"
        reference_name, reference_hash = origin["references"]["arm"]
        reference = raw_dir / reference_name
        source_path = aligned_dir / origin["array_file"]
        if (sha256(reference) != reference_hash or sha256(source_path) != origin["sha256"]
                or episode["source_sha256"] != origin["sha256"]):
            raise ValueError(f"{trajectory}: source arrays or reference differ in provenance")
        reference_range = np.ptp(np.loadtxt(reference, delimiter=",")[:, 1:5], axis=0)
        filename = "_".join(episode[k] for k in utils.filename_fields)
        flight, = utils.load_data(str(destination / episode["split"]), expnames=[filename])
        ticks = flight["tick"].astype(np.intp)
        if len(ticks) != episode["samples"]:
            raise ValueError(f"{trajectory}: mismatched sample count")
        with np.load(source_path) as raw:
            command_range = np.ptp(np.rad2deg(raw["arm_position_command_rad"][ticks]), axis=0)
            measured_range = np.ptp(np.rad2deg(raw["arm_q_dq_label"][ticks, :4]), axis=0)
        if not all(np.isfinite(values).all()
                   for values in (reference_range, command_range, measured_range)):
            raise ValueError(f"{trajectory}: non-finite arm data")
        if (bool(reference_range.any()) != (motion == "moving")
                or bool(command_range.any()) != (motion == "moving")):
            raise ValueError(f"{trajectory}: collection mode disagrees with reference or joint commands")
        episode.update(
            arm_motion=motion,
            arm_profile=profile,
            base_profile=attempt["base"],
            base_speed=attempt.get("base_speed"),
            attitude_excitation="attitude_fraction" in origin["references"],
            arm_reference_sha256=reference_hash,
            arm_reference_span_deg=reference_range.tolist(),
            arm_command_span_deg=command_range.tolist(),
            arm_measured_span_deg=measured_range.tolist(),
        )
    manifest["arm_motion_annotation"] = {
        "collection_progress_sha256": aligned["collection_manifest_sha256"],
        "rule": "Use the completed collection arm profile and verify the reference and published command.",
        "scope": "A trajectory is marked moving if it contains planned arm motion, including any holds.",
        "span": "Per joint max minus min. Command and feedback use the exported sample ticks.",
    }
    with TemporaryDirectory(dir=destination) as tmp:
        staged = Path(tmp) / "manifest.json"
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staged.replace(manifest_file)


def decode_pwm(payload, offset):
    count, = struct.unpack_from("<I", payload, offset)
    if count < 6:
        raise ValueError(f"Expected six RC output channels, found {count}")
    return struct.unpack_from("<6H", payload, offset + 4)


def flight_data(ros, stream, raw, labels):
    ticks = raw["command_header_ns"]
    receipt = raw["command_receipt_ns"]
    np.testing.assert_array_equal(labels["time_ns"], ticks)
    # Every valid center must have four valid consecutive transitions.
    centers = np.flatnonzero(labels["valid"])
    if not len(centers) or centers.min() < 2 or centers.max() >= len(ticks) - 2:
        raise ValueError("Invalid five-point label centers")
    if not raw["valid_model_step"][centers[:, None] + np.arange(-2, 2)].all():
        raise ValueError("Label crosses a masked interval")
    ix = ros.causal_indices(stream, ticks[centers], receipt[centers])
    keep = ix >= 0
    ix, centers = ix[keep], centers[keep]
    if not len(centers):
        raise ValueError("No centers with causal RC output")
    pwm = stream["values"][ix]
    if np.any((pwm == 0) | (pwm == 65535)):
        raise ValueError("Invalid RC output channel on selected centers")
    fields = {
        "t": raw["time_s"][centers], "tick": centers,
        "v": raw["p_v_causal_world"][centers, 3:6],
        "q": raw["q_wb_causal_xyzw"][centers],
        "pwm": pwm,
        "pwm_age_s": (ticks[centers] - stream["stamp"][ix]) / 1e9,
        "arm_q_dq": raw["arm_q_dq_causal"][centers],
        TARGET: labels["centered_residual_world_m_s2"][centers],
    }
    if not all(np.isfinite(a).all() for a in fields.values()):
        raise ValueError("Non-finite flight data")
    np.testing.assert_allclose(np.linalg.norm(fields["q"], axis=1), 1, atol=1e-6)
    return fields


def export(source, destination):
    # Reuse the source project's ROS1 parser and its two-clock causality rule.
    sys.path.insert(0, str(source / "scripts"))
    import prepare_realworld_freeflight as ros

    aligned = source / "outputs/realworld-freeflight-20261207"
    label_dir = source / "outputs/realworld-freeflight-neural-fly-labels-20261207"
    manifest_file = aligned / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    summary = json.loads((label_dir / "summary.json").read_text())
    if ros.sha(manifest_file) != summary["source_manifest_sha256"]:
        raise ValueError("Labels and aligned flights have different provenance")
    by_id = {row["trajectory"]: row for row in summary["trajectories"]}
    by_bag = defaultdict(list)
    for episode in manifest["episodes"]:
        by_bag[episode["bag"]].append(episode)

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ros.TOPICS = {RC_OUT}
    rows = []
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for name, episodes in by_bag.items():
            bag_path = source / "data/realworld_freeflight" / name
            if ros.sha(bag_path) != manifest["bags"][name]["sha256"]:
                raise ValueError(f"Source bag changed: {name}")
            types, bag, _ = ros.read_bag(bag_path, include_messages=True)
            if types.get(RC_OUT) != ["mavros_msgs/RCOut"]:
                raise ValueError(f"Unexpected RCOut type in {name}")
            stream = ros.decode(bag[RC_OUT], decode_pwm)
            for ep in episodes:
                info = by_id[ep["trajectory"]]
                flight = aligned / ep["array_file"]
                if (ros.sha(flight) != ep["sha256"] or ep["sha256"] != info["source_sha256"]
                        or ep["split"] != info["split"]):
                    raise ValueError(f"Mismatched source or split for {flight.name}")
                with np.load(flight) as raw, np.load(label_dir / info["labels"]) as labels:
                    fields = flight_data(ros, stream, raw, labels)
                trajectory = f"traj{ep['trajectory']:03d}"
                metadata = dict(vehicle="am960", trajectory=trajectory, method="pid", condition="nowind")
                utils.save_data([{**fields, **metadata}], str(stage / ep["split"]), fields=fields)
                rows.append(dict(**metadata, split=ep["split"], bag=name, flight_id=ep["flight_id"],
                                 source_file=flight.name, source_sha256=ep["sha256"],
                                 label_sha256=ros.sha(label_dir / info["labels"]),
                                 valid_centers=info["valid"], samples=len(fields["t"]),
                                 max_pwm_age_s=float(fields["pwm_age_s"].max())))
        (stage / "manifest.json").write_text(json.dumps({
            "source_manifest_sha256": summary["source_manifest_sha256"],
            "features": ["v_world_m_s", "q_body_to_world_xyzw", "rc_out_channels_1_to_6_us"],
            "target": TARGET, "episodes": rows,
        }, indent=2) + "\n")
        annotate_arm_motion(source, stage)
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source_option = parser.add_mutually_exclusive_group()
    source_option.add_argument("--export-from", type=Path, help="Root of am_residual_learning")
    source_option.add_argument("--annotate-arm-from", type=Path,
                               help="Add arm motion metadata to an existing export")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--arm-motion", choices=ARM_GROUPS)
    args = parser.parse_args()
    if args.export_from:
        export(args.export_from.resolve(), args.data)
    elif args.annotate_arm_from:
        annotate_arm_motion(args.annotate_arm_from.resolve(), args.data)
    for split in ("train", "test"):
        data = load_split(split, args.data, arm_motion=args.arm_motion)
        counts = f"{split}: {len(data)} trajectories, {sum(len(d.X) for d in data)} samples"
        if data:
            counts += f", {data[0].X.shape[1]} inputs, {data[0].Y.shape[1]} outputs"
        print(counts)
