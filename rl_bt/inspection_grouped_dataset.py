"""Read versioned offline samples for the synthetic inspection reserve study."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


SPLITS = ("train", "dev", "test")
PROFILES = ("ul", "uc")
FEATURES = ("initial_energy", "entry_energy", "early_log_lr", "mean_reward", "mean_task_energy",
            "legal_count", "best_immediate", "min_energy_for_best", "best_immediate_at_40",
            "best_immediate_at_70")
RESERVE_PERCENT = (0, 25, 40, 55, 70, 85)
LAYOUT_COLUMNS = ("origin", "budget", "sites", "release", "deadline", "energy")
LABEL_AXES = ("layout", "early", "late", "reserve_arm")
SCHEMA_VERSION = 1


def sha256(path):
    # The isolated ROS Humble map consumer also runs this helper on Python 3.10.
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def layout_ids(**geometry):
    """Fingerprint the common full layout; these IDs are solely for grouping."""
    columns = [np.asarray(geometry[key]) for key in LAYOUT_COLUMNS]
    n = columns[0].size
    shapes = ((n,), (n,), (n, 8, 3), (n, 8), (n, 8, 3), (n, 8, 3))
    if not n or any(a.shape != shape or a.dtype.kind not in "iu" for a, shape in zip(columns, shapes, strict=True)):
        raise ValueError("Invalid common layout geometry")
    table = np.concatenate([a.reshape(a.shape[0], -1) for a in columns], axis=1).astype("<i8", copy=False)
    return np.array([hashlib.sha256(row.tobytes()).hexdigest().encode("ascii") for row in table], dtype="S64")


@dataclass(frozen=True)
class Split:
    layout_id: np.ndarray
    public_features: np.ndarray
    final_points: np.ndarray

    def regression_rows(self, match_rate):
        """Return public inputs and counterfactual targets, early-direction first.

        A split's group IDs are intentionally absent from the model inputs.
        Fitting and model selection must only use train and dev respectively.
        """
        if not 0. <= match_rate <= 1.:
            raise ValueError("Match rate must lie in [0, 1]")
        y = self.final_points
        shaped = np.stack([match_rate * y[:, e, e] + (1. - match_rate) * y[:, e, 1 - e] for e in range(2)])
        return self.public_features.transpose(1, 0, 2).reshape(-1, len(FEATURES)), shaped.reshape(-1, len(RESERVE_PERCENT))


def read_splits(folder, profile):
    """Check all three split payloads and reject a common layout across splits."""
    folder = Path(folder)
    if profile not in PROFILES:
        raise ValueError(f"Unknown inspection profile: {profile}")
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (info["schema_version"] != SCHEMA_VERSION or tuple(info["public_features"]) != FEATURES
            or tuple(info["reserve_percent"]) != RESERVE_PERCENT or info["early_late_order"] != ["low", "high"]
            or tuple(info["label_axes"]) != LABEL_AXES):
        raise ValueError("Unsupported grouped inspection dataset schema")
    result, seen = {}, set()
    for name in SPLITS:
        path = folder / profile / f"{name}.npz"
        entry = info["profiles"][profile][name]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {profile}/{name}")
        with np.load(path, allow_pickle=False) as raw:
            if set(raw) != {"layout_id", "public_features", "final_points"}:
                raise ValueError(f"Unexpected arrays: {profile}/{name}")
            split = Split(raw["layout_id"], raw["public_features"], raw["final_points"])
        n = entry["layouts"]
        if (not isinstance(n, int) or n <= 0 or split.layout_id.shape != (n,) or split.layout_id.dtype != "S64"
                or split.public_features.shape != (n, 2, len(FEATURES)) or split.public_features.dtype != np.dtype("float64")
                or not np.isfinite(split.public_features).all()
                or split.final_points.shape != (n, 2, 2, len(RESERVE_PERCENT))
                or split.final_points.dtype.kind not in "iu" or (split.final_points < 0).any()):
            raise ValueError(f"Invalid array shape, type or value: {profile}/{name}")
        groups = set(split.layout_id.tolist())
        if len(groups) != n or any(not re.fullmatch(rb"[0-9a-f]{64}", item) for item in groups):
            raise ValueError(f"Invalid or duplicate layout IDs in {profile}/{name}")
        if seen.intersection(groups):
            raise ValueError(f"Layout overlaps earlier splits: {profile}/{name}")
        seen.update(groups)
        for array in (split.layout_id, split.public_features, split.final_points):
            array.flags.writeable = False
        result[name] = split
    return result
