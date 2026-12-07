"""Read reserved TDT telemetry only after model freeze, without action labels.

Observed structure HP and robot motion chronology are descriptive references.
No mapping of 2026 coordinates to the 2027 CAD is claimed.
"""
from __future__ import annotations
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import numpy as np
from rl_bt.inspection_grouped_dataset import sha256
from scripts.prepare_uc_mission_course import ROOT,write_json


def audit(trained,out):
    out.mkdir(parents=True,exist_ok=False)
    complete=json.loads((trained/'complete.json').read_text())
    for name,digest in complete['weights'].items():assert sha256(trained/name)==digest
    db=ROOT/'runs/uc_map_and_dataset_audit_20261205/rmuc_2026_region_dataset.sqlite'
    index=ROOT/'runs/uc_map_and_dataset_audit_20261205/sentry_splits.json'
    expected=json.loads((ROOT/'runs/dataset_integrity_check_20261205/reproducible.json').read_text())['historical_archive']
    assert sha256(db)==expected['database_sha256'] and sha256(index)==expected['index_sha256']
    items=json.loads(index.read_text())['tdt_holdout'];rounds=[]
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
        for item in items:
            game=item['game_id'];own='红' if item['red']=='东北大学' else '蓝';enemy='蓝' if own=='红' else '红'
            rows=con.execute('SELECT 时刻秒,当前血量,最大血量,x,y FROM timeseries '
                'WHERE game_id=? AND 学校名=? AND 机器人类型=? ORDER BY 时刻秒',
                (game,'东北大学','哨兵')).fetchall()
            structures=con.execute('SELECT 时刻秒,阵营,机器人类型,当前血量 FROM timeseries '
                'WHERE game_id=? AND 机器人类型 IN (?,?) ORDER BY 时刻秒',
                (game,'前哨站','基地')).fetchall()
            zeros=[float(t) for t,side,kind,hp in structures if side==enemy and kind=='前哨站' and hp==0]
            own_final=[(t,hp) for t,side,kind,hp in structures if side==own and kind=='基地']
            enemy_final=[(t,hp) for t,side,kind,hp in structures if side==enemy and kind=='基地']
            common=sorted(set(t for t,_ in own_final)&set(t for t,_ in enemy_final))
            at=common[-1] if common else None
            difference=None if at is None else float(dict(own_final)[at]-dict(enemy_final)[at])
            losses=[];gains=[];after=[]
            for a,b in zip(rows,rows[1:]):
                if b[0]-a[0]!=1 or a[1] is None or b[1] is None:continue
                if b[1]<a[1]:losses.append(dict(at_s=float(b[0]),hp_delta=float(b[1]-a[1])))
                if b[1]>a[1]:gains.append(dict(at_s=float(b[0]),hp_delta=float(b[1]-a[1])))
            if zeros:
                after=[dict(at_s=float(t),hp=hp,archived_x=x,archived_y=y) for t,hp,m,x,y in rows
                       if zeros[0]<=t<=zeros[0]+10]
            rounds.append(dict(game_id=game,series=item['series'],rows=len(rows),
                observed_enemy_outpost_first_zero_s=None if not zeros else min(zeros),
                observed_base_difference_at_last_shared_second=difference,last_shared_second=at,
                hp_loss_events=losses,hp_gain_events=gains,first_10s_after_outpost=after))
    times=[r['observed_enemy_outpost_first_zero_s'] for r in rounds if r['observed_enemy_outpost_first_zero_s'] is not None]
    write_json(out/'summary.json',dict(rounds=rounds,round_count=len(rounds),telemetry_rows=sum(r['rows'] for r in rounds),
        observed_outpost_zero_count=len(times),observed_outpost_zero_median_s=None if not times else float(np.median(times)),
        database_sha256=sha256(db),index_sha256=sha256(index),frozen_weights=complete['weights'],
        usable_as='reserved descriptive timing and HP chronology only; not policy success or action supervision',
        action_labels=0,coordinate_registration_2026_to_2027=False,
        hp_gain_does_not_prove_supply_arrival=True,observed_structure_zero_not_attributed_to_sentry=True,
        remaining_weight_hashes_verified=all(sha256(trained/name)==digest for name,digest in complete['weights'].items())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trained',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.trained,a.out)
