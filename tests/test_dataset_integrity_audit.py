import json
import sqlite3

import numpy as np
import pytest

from rl_bt.inspection_grouped_dataset import FEATURES, LABEL_AXES, RESERVE_PERCENT, sha256
from scripts.audit_dataset_integrity import historical, synthetic


def history_fixture(tmp_path):
    db, index = tmp_path/"archive.sqlite", tmp_path/"index.json"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE matches (game_id INTEGER, 赛区 TEXT, 场次号 INTEGER, 局号 INTEGER)")
        con.executemany("INSERT INTO matches VALUES (?, ?, ?, ?)",
                        [(1, "a", 1, 1), (2, "a", 1, 2), (3, "b", 1, 1)])
    doc = dict(source_sha256=sha256(db),
               development_candidates=[dict(game_id=1, series=["a", 1], round=1)],
               tdt_holdout=[dict(game_id=3, series=["b", 1], round=1)])
    index.write_text(json.dumps(doc))
    return db, index, doc


def test_historical_index_verified_against_source(tmp_path):
    db, index, _ = history_fixture(tmp_path)
    result = historical(db, index)
    assert result["indexed_identities_verified"]
    assert result["source_match_count"] == 3
    assert result["indexed_rounds"] == 2


@pytest.mark.parametrize("fault, expected", [
    ("checksum", "checksum mismatch"),
    ("identity", "absent or mismatched"),
    ("duplicate", "Duplicate index identity"),
    ("overlap", "overlaps folds"),
])
def test_historical_rejects_inconsistent_split(tmp_path, fault, expected):
    db, index, doc = history_fixture(tmp_path)
    if fault == "checksum":
        doc["source_sha256"] = "0"*64
    elif fault == "identity":
        doc["tdt_holdout"][0]["round"] = 2
    elif fault == "duplicate":
        doc["tdt_holdout"] *= 2
    else:
        doc["tdt_holdout"] = [dict(game_id=2, series=["a", 1], round=2)]
    index.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=expected):
        historical(db, index)


def test_cross_profile_split_overlap_rejected(tmp_path):
    manifest = dict(schema_version=1, public_features=FEATURES,
                    reserve_percent=RESERVE_PERCENT, early_late_order=["low", "high"],
                    label_axes=LABEL_AXES, profiles={})
    for p, profile in enumerate(("ul", "uc")):
        (tmp_path/profile).mkdir()
        entries = manifest["profiles"][profile] = {}
        for i, name in enumerate(("train", "dev", "test")):
            identity = 0 if profile == "uc" and name == "test" else p*3+i
            path = tmp_path/profile/f"{name}.npz"
            np.savez(path, layout_id=np.array([f"{identity:064x}".encode()], dtype="S64"),
                     public_features=np.zeros((1, 2, len(FEATURES))),
                     final_points=np.zeros((1, 2, 2, len(RESERVE_PERCENT)), dtype=np.int64))
            entries[name] = dict(layouts=1, sha256=sha256(path))
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cross-profile layout"):
        synthetic(tmp_path)
