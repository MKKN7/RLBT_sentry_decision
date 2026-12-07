"""Inventory both sentry slots for every historical round, with no outcome columns."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from rl_bt.inspection_grouped_dataset import sha256
from scripts.audit_dataset_integrity import FOLDS
from scripts.audit_rmuc_sentry_time_coverage import continuity


def summarize(streams):
    counts = Counter()
    groups, games, teams = set(), set(), set()
    for row in streams:
        groups.add(tuple(row["series"]))
        games.add(row["game_id"])
        teams.add(row["school"])
        counts["streams"] += 1
        counts["streams_with_rows"] += bool(row["rows"])
        counts["rows"] += row["rows"]
        counts["missing_interior_seconds"] += row["missing_interior_seconds"] or 0
        for k in ("duplicate_second_rows", "non_grid_or_outside_round_rows", "missing_robot_ids"):
            counts[k] += row[k]
        counts["streams_with_multiple_ids"] += row["distinct_robots"] > 1
    return dict(series=len(groups), rounds=len(games), teams=len(teams), **counts)


def cross_team(db, index, integrity):
    reference = json.loads(integrity.read_text())["historical_archive"]
    hashes = {"database_sha256": sha256(db), "index_sha256": sha256(index)}
    if any(reference[k] != v for k, v in hashes.items()):
        raise ValueError("Database or fold indices differ from the verified archive")
    indices = json.loads(index.read_text())
    group_fold = {tuple(r["series"]): f for f in FOLDS for r in indices[f]}
    tdt = "东北大学"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        rounds = {}
        for game, area, series, red, blue, duration in con.execute(
                "SELECT game_id, 赛区, 场次号, 红方学校, 蓝方学校, 时长秒 FROM matches"):
            if game in rounds or type(duration) is not int or duration < 1:
                raise ValueError(f"Invalid round: {game}")
            group = area, series
            fold = group_fold.get(group, "unindexed_series")
            if (tdt in (red, blue)) != (fold == "tdt_holdout"):
                raise ValueError("TDT round and whole-series holdout membership disagree")
            rounds[game] = group, duration, fold, {"红": red, "蓝": blue}

        samples, unassigned = defaultdict(list), Counter()
        for game, side, school, timestamp, robot in con.execute(
                "SELECT game_id, 阵营, 学校名, 时刻秒, robot_id FROM timeseries WHERE 机器人类型='哨兵'"):
            if game not in rounds or rounds[game][3].get(side) != school:
                unassigned["unmatched_round_side_school"] += 1
            else:
                samples[game, side].append((timestamp, robot))
    streams = [dict(game_id=game, series=group, fold=fold, side=side, school=school,
                    **continuity(samples[game, side], duration))
               for game, (group, duration, fold, schools) in sorted(rounds.items())
               for side, school in schools.items()]
    by_fold, by_region, by_school = (defaultdict(list) for _ in range(3))
    for row in streams:
        by_fold[row["fold"]].append(row)
        by_region[row["series"][0]].append(row)
        by_school[row["school"]].append(row)
    return dict(schema="rmuc_cross_team_coverage_v1", scope="historical identity/time QA; no policy labels",
                **hashes, integrity_report_sha256=sha256(integrity), summary=summarize(streams),
                unassigned_rows=dict(unassigned), per_fold={k: summarize(rows) for k, rows in by_fold.items()},
                per_region={k: summarize(rows) for k, rows in by_region.items()},
                per_school={k: summarize(rows) | dict(folds=sorted({r["fold"] for r in rows}))
                            for k, rows in by_school.items()},
                non_contiguous_or_empty_streams=[
                    row for row in streams if not row["rows"] or row["missing_interior_seconds"]
                    or row["duplicate_second_rows"] or row["non_grid_or_outside_round_rows"]
                    or row["missing_robot_ids"] or row["distinct_robots"] > 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "index", "integrity", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = cross_team(args.database, args.index, args.integrity)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(result["summary"], flush=True)
