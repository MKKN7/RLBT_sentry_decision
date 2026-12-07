"""Annotate archived synthetic UC replay frames; outputs labels, never intents."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT = Path("runs/uc_map_and_dataset_audit_20261205/final/demo_trace.json")
MISSING_WINDOW_MS = (10_000, 14_000)


def label_frames(frames, *, missing_window=None):
    """Compare adjacent public HP snapshots in one completed simulation."""
    if not frames:
        raise ValueError("Expected decision frames and a terminal frame")
    rows = []
    previous_hp, previous_t = None, -1
    for i, f in enumerate(frames):
        at, hp = f["t"], f["public_hp"]
        if type(at) is not int or at <= previous_t or (
                hp is not None and (type(hp) is not int or hp < 0)):
            raise ValueError("Expected ordered snapshots with nonnegative integer public HP or null")
        if missing_window is not None and missing_window[0] <= at < missing_window[1]:
            hp = None
        if i == len(frames) - 1:
            label = "terminal"
        elif hp is None:
            label = "unknown"
        elif hp == 0:
            label = "zero_hp"
        elif previous_hp in (None, 0):
            label = "baseline"
        elif hp < previous_hp:
            label = "spin"
        else:
            label = "unchanged_or_healed"
        rows.append(dict(t_ms=at, public_hp=hp, decision_label=label))
        previous_hp, previous_t = hp, at
    return rows


def report(path):
    payload = path.read_bytes()
    doc = json.loads(payload)
    if doc.get("schema") != "uc_standoff_demo_v2" or doc.get("simulation_only") is not True:
        raise ValueError("Expected the archived synthetic UC standoff replay format")
    branches = {}
    for key in ("replay", "without_alert"):
        branch = doc[key]
        if branch["outcome"]["done"] is not True or branch["frames"][-1]["t"] != 420_000:
            raise ValueError("Expected one completed archived synthetic round")
        reference = label_frames(branch["frames"])
        masked = label_frames(branch["frames"], missing_window=MISSING_WINDOW_MS)
        start = MISSING_WINDOW_MS[0]
        if [r for r in reference if r["t_ms"] < start] != [r for r in masked if r["t_ms"] < start]:
            raise AssertionError("Missing observation altered earlier decisions")
        branches[key] = {}
        for name, rows in (("public_hp", reference), ("masked_public_hp", masked)):
            markers = [r["t_ms"] for r in rows if r["decision_label"] == "spin"]
            branches[key][name] = dict(frame_count=len(rows), spin_labels=len(markers),
                                       first_spin_ms=markers[0] if markers else None,
                                       spin_times_ms=markers, rows=rows)
    return dict(schema="uc_synthetic_hp_decision_annotation_v1",
                scope="retrospective synthetic labels; no intent, control, or historical combat inference",
                input_path=str(path.resolve()), input_sha256=hashlib.sha256(payload).hexdigest(),
                missing_window_ms=MISSING_WINDOW_MS, branches=branches, new_training_samples=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for branch, modes in result["branches"].items():
        print(branch, {mode: (v["frame_count"], v["spin_labels"], v["first_spin_ms"]) for mode, v in modes.items()})
