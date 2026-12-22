"""Shared 3-second trajectory features for real NGSIM and CARLA observations."""

import numpy as np


HISTORY_SECONDS = 3
HORIZON_SECONDS = 1
FREQUENCIES = (10, 5, 2)
FEATURE_NAMES = [
    "speed_last_mps", "speed_mean_mps", "speed_std_mps", "speed_change_mps",
    "acceleration_last_mps2", "acceleration_mean_mps2", "acceleration_min_mps2", "acceleration_max_mps2",
    "forward_displacement_m", "right_displacement_m", "lateral_range_m", "path_length_m",
    "heading_change_right_deg", "lateral_velocity_mps", "stopped_fraction",
    "leader_present_fraction", "leader_gap_last_m", "leader_gap_mean_m", "vehicle_length_m", "vehicle_width_m",
]


def window_features(positions, speeds, accelerations, gaps, has_leader, lengths, widths, frequency):
    """Return features using only observations within each historical window.

    positions use ordinary right-handed Cartesian coordinates, where a positive
    cross product is leftward. CARLA y is negated when constructing the inputs.
    All spatial measurements are metres and speed is m/s.
    """
    positions = np.asarray(positions, dtype=np.float64)
    speeds = np.asarray(speeds, dtype=np.float64)
    accelerations = np.asarray(accelerations, dtype=np.float64)
    gaps = np.asarray(gaps, dtype=np.float64)
    has_leader = np.asarray(has_leader, dtype=bool)
    expected_steps = HISTORY_SECONDS * frequency + 1
    if positions.ndim != 3 or positions.shape[1:] != (expected_steps, 2):
        raise ValueError(f"Expected position windows of {expected_steps} two-dimensional observations.")
    if any(array.shape != positions.shape[:2] for array in (speeds, accelerations, gaps, has_leader)):
        raise ValueError("Window feature arrays must have the same sample/time shape.")

    relative = positions - positions[:, :1, :]
    reference = relative[:, frequency, :].copy()
    short = np.linalg.norm(reference, axis=1) < 0.05
    reference[short] = relative[short, -1, :]
    norms = np.linalg.norm(reference, axis=1)
    stationary = norms < 0.05
    reference[stationary] = (1.0, 0.0)
    norms[stationary] = 1.0
    forward_unit = reference / norms[:, None]
    right_unit = np.column_stack((forward_unit[:, 1], -forward_unit[:, 0]))
    forward = np.einsum("ntc,nc->nt", relative, forward_unit)
    right = np.einsum("ntc,nc->nt", relative, right_unit)

    last_vector = positions[:, -1, :] - positions[:, -1 - frequency, :]
    last_norm = np.linalg.norm(last_vector, axis=1)
    heading_forward = np.einsum("nc,nc->n", last_vector, forward_unit)
    heading_right = np.einsum("nc,nc->n", last_vector, right_unit)
    heading_change = np.degrees(np.arctan2(heading_right, heading_forward))
    heading_change[(last_norm < 0.05) | stationary] = 0.0

    path_length = np.linalg.norm(np.diff(positions, axis=1), axis=2).sum(axis=1)
    available_gap = np.isfinite(gaps) & has_leader & (gaps > 0)
    gap_count = available_gap.sum(axis=1)
    gap_total = np.where(available_gap, gaps, 0).sum(axis=1)
    gap_mean = np.divide(gap_total, gap_count, out=np.full(len(gaps), np.nan), where=gap_count > 0)
    gap_last = np.where(available_gap[:, -1], gaps[:, -1], np.nan)

    result = np.column_stack([
        speeds[:, -1], speeds.mean(axis=1), speeds.std(axis=1), speeds[:, -1] - speeds[:, 0],
        accelerations[:, -1], accelerations.mean(axis=1), accelerations.min(axis=1), accelerations.max(axis=1),
        forward[:, -1], right[:, -1], np.ptp(right, axis=1), path_length,
        heading_change, right[:, -1] / HISTORY_SECONDS, (speeds <= 0.5).mean(axis=1),
        has_leader.mean(axis=1), gap_last, gap_mean, np.asarray(lengths), np.asarray(widths),
    ]).astype(np.float32)
    return result


def features_from_telemetry(history, frequency):
    """Create one feature row from 31 consecutive 10 Hz telemetry records."""
    if frequency not in FREQUENCIES:
        raise ValueError(f"Unsupported frequency: {frequency}")
    if len(history) < HISTORY_SECONDS * 10 + 1:
        return None
    samples = list(history)[-(HISTORY_SECONDS * 10 + 1):][::10 // frequency]
    positions = np.array([[[row["x"], row["y"]] for row in samples]])
    speeds = np.array([[row["speed"] for row in samples]])
    accelerations = np.array([[row["acceleration"] for row in samples]])
    gaps = np.array([[np.nan if row.get("gap") is None else row["gap"] for row in samples]])
    has_leader = np.array([[bool(row.get("has_leader")) for row in samples]])
    return window_features(positions, speeds, accelerations, gaps, has_leader,
                           [samples[-1]["length"]], [samples[-1]["width"]], frequency)[0]
