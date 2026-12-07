"""Inspect the public RMUC 2026 attachment and index whole-series sentry folds."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3


SOURCE = "https://bbs.robomaster.com/article/1936220?source=1"
TDT = "东北大学"
DEVELOPMENT = ("同济大学", "华南理工大学", "哈尔滨工业大学", "南京理工大学江阴校区")


def inventory(db):
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
        args = (TDT, *DEVELOPMENT)
        places = ",".join("?" for _ in args)
        rows = conn.execute(f"""SELECT 赛区,场次号,局号,game_id,web_game_id,红方学校,蓝方学校,胜方,时长秒
                         FROM matches WHERE 红方学校 IN ({places}) OR 蓝方学校 IN ({places})
                         ORDER BY 赛区,场次号,局号""", (*args,*args)).fetchall()
        result = {"tdt_holdout": [], "development_candidates": []}
        for region,series,round_id,uid,web_id,red,blue,winner,duration in rows:
            tdt = TDT in (red,blue)
            schools = (TDT,) if tdt else tuple(s for s in (red,blue) if s in DEVELOPMENT)
            data = conn.execute("""SELECT 学校名, COUNT(*), COUNT(x), COUNT(y), MIN(时刻秒), MAX(时刻秒)
                        FROM timeseries WHERE game_id=? AND 机器人类型='哨兵' GROUP BY 学校名""", (uid,)).fetchall()
            sentries = {s:dict(rows=n,x_rows=nx,y_rows=ny,first_s=a,last_s=b)
                        for s,n,nx,ny,a,b in data if s in schools}
            if not sentries:
                continue
            entry = dict(series=[region,series], round=round_id, game_id=uid, web_game_id=web_id,
                         red=red, blue=blue, winner=winner, length_s=duration, sentries=sentries)
            if tdt:
                side = "红" if red==TDT else "蓝"
                other = "蓝" if side=="红" else "红"
                outpost = conn.execute("""SELECT 时刻秒,当前血量 FROM timeseries
                              WHERE game_id=? AND 机器人类型='前哨站' AND 阵营=?
                              AND 当前血量 IS NOT NULL ORDER BY 时刻秒""", (uid,other)).fetchall()
                entry["opponent_outpost_first_observed_zero_s"] = next((t for t,hp in outpost if hp==0),None)
            result["tdt_holdout" if tdt else "development_candidates"].append(entry)
    left,right = ({tuple(r["series"]) for r in v} for v in result.values())
    if not left or left & right:
        raise ValueError("Expected a nonempty TDT holdout without series overlap")
    with db.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    return dict(source=SOURCE, license="CC BY-NC-SA 4.0", source_sha256=digest,
                scope="whole-series index; outcomes and position observations, no action/aim labels, no 2027 registration",
                summary={k:dict(series=len({tuple(r["series"]) for r in v}), rounds=len(v),
                                sentry_rows=sum(s["rows"] for r in v for s in r["sentries"].values()))
                         for k,v in result.items()}, **result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=inventory(args.db)
    with args.out.open("x",encoding="utf-8") as out:
        json.dump(result,out,ensure_ascii=False,indent=2)
        out.write("\n")
    print(json.dumps(result["summary"],ensure_ascii=False))


if __name__=="__main__":
    main()
