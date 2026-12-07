"""Measure historical sentry time coverage without reading outcomes or telemetry values."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from rl_bt.inspection_grouped_dataset import sha256
from scripts.audit_dataset_integrity import FOLDS


def continuity(rows, duration):
    """Count missing seconds only between the first and last observations."""
    good = Counter()
    invalid = 0
    for timestamp, _ in rows:
        if (not isinstance(timestamp, (float, int)) or not math.isfinite(timestamp)
                or not float(timestamp).is_integer() or not 0 <= timestamp <= duration):
            invalid += 1
        else:
            good[int(timestamp)] += 1
    timestamps = sorted(good)
    first, last = (timestamps[0], timestamps[-1]) if timestamps else (None, None)
    return dict(rows=len(rows), distinct_robots=len({robot for _, robot in rows if robot is not None}),
                missing_robot_ids=sum(robot is None for _, robot in rows),
                non_grid_or_outside_round_rows=invalid, duplicate_second_rows=sum(good.values()) - len(good),
                missing_interior_seconds=last-first+1-len(good) if timestamps else None,
                first_observed_s=first, seconds_from_last_observation_to_round_end=duration-last if timestamps else None)


def run(db, index, integrity):
    reference = json.loads(integrity.read_text())["historical_archive"]
    db_hash, index_hash = sha256(db), sha256(index)
    if (db_hash, index_hash) != (reference["database_sha256"], reference["index_sha256"]):
        raise ValueError("Historical inputs differ from the verified split archive")
    folds = json.loads(index.read_text())
    results = {}
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as con:
        matches = dict(con.execute("SELECT game_id, 时长秒 FROM matches"))
        observed_games, observed_rows = con.execute(
            "SELECT COUNT(DISTINCT game_id), COUNT(*) FROM timeseries WHERE 机器人类型 = '哨兵'").fetchone()
        for name in FOLDS:
            streams = []
            for row in folds[name]:
                game = row["game_id"]
                duration = matches[game]
                if type(duration) is not int or duration < 1:
                    raise ValueError(f"Invalid historical round duration: {game}")
                for school in row["sentries"]:
                    rows = con.execute(
                        "SELECT 时刻秒, robot_id FROM timeseries "
                        "WHERE game_id = ? AND 学校名 = ? AND 机器人类型 = '哨兵'", (game, school)).fetchall()
                    streams.append(dict(game_id=game, school=school, **continuity(rows, duration)))
            results[name] = dict(rounds=len(folds[name]), streams=len(streams),
                rows=sum(s["rows"] for s in streams), empty_streams=sum(not s["rows"] for s in streams),
                non_grid_or_outside_round_rows=sum(s["non_grid_or_outside_round_rows"] for s in streams),
                duplicate_second_rows=sum(s["duplicate_second_rows"] for s in streams),
                missing_interior_seconds=sum(s["missing_interior_seconds"] or 0 for s in streams),
                missing_robot_ids=sum(s["missing_robot_ids"] for s in streams),
                streams_with_multiple_robot_ids=sum(s["distinct_robots"] > 1 for s in streams),
                first_observed_s_counts=dict(Counter(str(s["first_observed_s"]) for s in streams)),
                unobserved_end_seconds_counts=dict(Counter(str(s["seconds_from_last_observation_to_round_end"])
                                                          for s in streams)),
                by_stream=streams)
    return dict(schema="rmuc_sentry_time_coverage_v1", database_sha256=db_hash, index_sha256=index_hash,
                integrity_report_sha256=sha256(integrity), rounds_with_sentry_rows=observed_games,
                source_rounds=len(matches), source_sentry_rows=observed_rows, folds=results,
                scope="archived per-second grid coverage; no transport, behavior, or action labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--integrity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.database, args.index, args.integrity)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
