"""Measure observed base progression in the public RMUC 2026 data."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from statistics import median


LANDMARKS = (.80, .60, .40, .20, .10, .05)
SIDE = ("红", "蓝")


def observation(conn, gid, winner, duration):
    by_side = {k: [] for k in SIDE}
    for t, side, hp, cap in conn.execute("""SELECT 时刻秒,阵营,当前血量,最大血量 FROM timeseries
                       WHERE game_id=? AND 机器人类型='基地' ORDER BY 时刻秒,阵营""", (gid,)):
        if side in by_side and hp is not None and cap and 0<=hp<=cap and 0<=t<=duration:
            by_side[side].append((t,hp,cap))
    if not all(by_side.values()):
        return dict(length_s=duration, observation="missing_base_feed", bases={})
    bases = {}
    for side, series in by_side.items():
        landmarks={}
        for level in LANDMARKS:
            previous = None
            for t,hp,cap in series:
                if hp>0 and hp/cap<=level and previous is not None and previous[1]/previous[2]>level:
                    landmarks[str(level)] = dict(s=t,previous_s=previous[0],fraction=hp/cap)
                    break
                previous=t,hp,cap
        end_t,end_hp,cap=series[-1]
        bases[side]=dict(last_s=end_t,last_hp=end_hp,cap=cap,first_zero_s=next((t for t,hp,_ in series if hp==0),None),
                         minimum_fraction=min(hp/c for _,hp,c in series),crossings=landmarks)
    zero=[k for k in SIDE if bases[k]["first_zero_s"] is not None]
    if len(zero)==1 and winner in SIDE and zero[0]!=winner:
        status="observed_loser_base_zero"
    elif zero:
        status="zero_requires_reconciliation"
    elif duration<420:
        status="early_end_base_zero_unobserved"
    elif all(base["last_s"]>=419 and base["last_hp"]>0 for base in bases.values()):
        status="timeout_last_sample_both_positive"
    else:
        status="terminal_sample_incomplete"
    return dict(length_s=duration,observation=status,bases=bases)


def audit(db, splits):
    with db.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    if digest!=splits["source_sha256"]:
        raise ValueError("Data does not match the whole-series split")
    dev, hold = ({r["game_id"] for r in splits[k]} for k in ("development_candidates","tdt_holdout"))
    if dev & hold:
        raise ValueError("Development and holdout IDs overlap")
    rows={"development":[],"tdt_holdout":[],"other":[]}
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as conn:
        for group,series,gid,winner,length in conn.execute("""SELECT 赛区,场次号,game_id,胜方,时长秒
                FROM matches ORDER BY 赛区,场次号,局号"""):
            phase="development" if gid in dev else "tdt_holdout" if gid in hold else "other"
            rows[phase].append(dict(series=[group,series],game_id=gid,winner=winner,**observation(conn,gid,winner,length)))
    pool_by_series={}
    for row in rows["development"]:
        banks=pool_by_series.setdefault(tuple(row["series"]),[])
        for side in row["bases"].values():
            # Per-series sampling avoids weighting long BOs or fast samplers.
            banks.extend({round(x["fraction"]*10_000) for x in side["crossings"].values()})
    groups = [dict(series=k,hp_2027=sorted(v)) for k,v in sorted(pool_by_series.items()) if v]
    summary={}
    for k,vs in rows.items():
        both=[r for r in vs if len(r["bases"])==2]
        finish=[r["length_s"] for r in vs if r["length_s"]<420]
        summary[k]=dict(rounds=len(vs),classifications=dict(Counter(r["observation"] for r in vs)),
            median_finish_s=median(r["length_s"] for r in vs),median_early_end_s=median(finish) if finish else None,
            base_max_values=sorted({b["cap"] for r in both for b in r["bases"].values()}),
            early_end_rounds=len(finish),rounds_with_base_below_half=sum(any(b["minimum_fraction"]<.5 for b in r["bases"].values()) for r in both))
    return dict(schema="uc_base_history_audit_v1",source=splits["source"],source_sha256=digest,
                historical_notes="Observed 1 Hz HP only; early end without sampled zero is not a verified base finish.",
                calibration_note="Development-only positive threshold crossings normalized to 10000; scenario initialization, not action/damage labels.",
                summary=summary,development_hp_by_series=groups,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("db","splits","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.db,json.loads(args.splits.read_text()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as out:
        json.dump(result,out,ensure_ascii=False,indent=2)
        out.write("\n")
    print(json.dumps(result["summary"],ensure_ascii=False))


if __name__=="__main__":
    main()
