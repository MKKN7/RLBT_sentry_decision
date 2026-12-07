"""Check archived dataset identities and split integrity without fitting models."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from rl_bt.inspection_grouped_dataset import PROFILES, read_splits, sha256


FOLDS = ("development_candidates", "tdt_holdout")


def historical(db: Path, index: Path):
    doc = json.loads(index.read_text(encoding="utf-8"))
    digest = sha256(db)
    if digest != doc["source_sha256"]:
        raise ValueError("Historical database checksum mismatch")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        if con.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Historical database integrity check failed")
        # Only record identity is read; no outcome, position or action data.
        rows = con.execute("SELECT game_id, 赛区, 场次号, 局号 FROM matches").fetchall()
    identities = {game: (region, series, round_id) for game, region, series, round_id in rows}
    if len(identities) != len(rows):
        raise ValueError("Duplicate source game identity")
    groups, games, counts = set(), set(), {}
    for fold in FOLDS:
        entries = doc[fold]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Empty or malformed index fold: {fold}")
        series_in_fold, games_in_fold, round_ids = set(), set(), set()
        for row in entries:
            game, group, round_id = row["game_id"], row["series"], row["round"]
            if (type(game) is not int or not isinstance(group, list) or len(group) != 2
                    or not isinstance(group[0], str) or type(group[1]) is not int
                    or type(round_id) is not int):
                raise ValueError(f"Invalid index identity: {fold}")
            group = tuple(group)
            key = (*group, round_id)
            if identities.get(game) != key:
                raise ValueError(f"Index identity absent or mismatched: {fold}")
            if game in games_in_fold or key in round_ids:
                raise ValueError(f"Duplicate index identity: {fold}")
            series_in_fold.add(group)
            games_in_fold.add(game)
            round_ids.add(key)
        if groups & series_in_fold or games & games_in_fold:
            raise ValueError("Historical game or series overlaps folds")
        groups.update(series_in_fold)
        games.update(games_in_fold)
        counts[fold] = dict(series=len(series_in_fold), rounds=len(games_in_fold))
    return dict(bytes=db.stat().st_size, database_sha256=digest, index_sha256=sha256(index),
                source_match_count=len(rows), indexed_rounds=len(games), fold_sizes=counts,
                sqlite_quick_check_ok=True, indexed_identities_verified=True,
                series_overlap=0, game_overlap=0)


def synthetic(folder: Path):
    counts, by_split = {}, {}
    for profile in PROFILES:
        checked = read_splits(folder, profile)
        counts[profile] = {}
        for name, split in checked.items():
            groups = set(split.layout_id.tolist())
            previously = by_split.setdefault(name, set())
            if any(groups & other for fold, other in by_split.items() if fold != name):
                raise ValueError("Synthetic cross-profile layout overlaps folds")
            previously.update(groups)
            counts[profile][name] = len(groups)
    return dict(layout_counts=counts, distinct_layouts=sum(map(len, by_split.values())),
                manifest_sha256=sha256(folder/"manifest.json"),
                checksums_shapes_finiteness_and_group_split_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.inspection.resolve()):
        parser.error("Store reports outside the input dataset")
    result = dict(schema="dataset_integrity_v1", scope="offline identity and integrity only",
                  historical_archive=historical(args.database, args.index),
                  synthetic_noncontact_inspection=synthetic(args.inspection))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
