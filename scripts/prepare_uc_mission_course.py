"""Freeze UC route proxy, existing group identities and development-only calibration."""
from __future__ import annotations
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np
from rl_bt.inspection_grouped_dataset import read_splits, sha256
from rl_bt.uc_mission_learning import NAMES
from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.uc_full_round_demo import Grid, SPAWN
from scripts.uc_standoff_demo import POINTS


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    db=ROOT/'runs/uc_map_and_dataset_audit_20261205/rmuc_2026_region_dataset.sqlite'
    index=ROOT/'runs/uc_map_and_dataset_audit_20261205/sentry_splits.json'
    integrity=json.loads((ROOT/'runs/dataset_integrity_check_20261205/reproducible.json').read_text())
    assert sha256(db)==integrity['historical_archive']['database_sha256']
    assert sha256(index)==integrity['historical_archive']['index_sha256']
    folds=json.loads(index.read_text());drops=[];rows=0;streams=0
    # Only HP deltas from the original development games, not winners, positions or TDT.
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
        for item in folds['development_candidates']:
            for school in item['sentries']:
                raw=con.execute('SELECT 时刻秒, robot_id, 当前血量, 最大血量 FROM timeseries '
                    'WHERE game_id=? AND 学校名=? AND 机器人类型=? ORDER BY robot_id, 时刻秒',
                    (item['game_id'],school,'哨兵')).fetchall()
                rows+=len(raw);streams+=1
                for a,b in zip(raw,raw[1:]):
                    if (a[1]==b[1] and b[0]-a[0]==1 and a[2] is not None and b[2] is not None
                            and a[3] and b[3]==a[3] and 0<b[2]<a[2]<=a[3]):
                        drops.append((a[2]-b[2])/a[3]*400)
    qs=np.quantile(drops,[.25,.5,.75]).tolist()
    config=json.loads((ROOT/'configs/uc_mission_course_v1.json').read_text())
    # Bound scaling: these are aggregate HP losses, not verified incoming attack rates.
    config['development_damage_hp_per_s']=np.clip(qs,4,30).tolist()
    write_json(out/'config.json',config)
    splits=read_splits(ROOT/'runs/inspection_grouped_dataset_20261123','uc')
    seeds={}
    for name,split in splits.items():
        seeds[name]=np.array([int(hashlib.sha256(b'uc-mission-v1:'+v).hexdigest()[:15],16)
                              for v in split.layout_id],dtype=np.int64)
    assert len(set(np.concatenate(list(seeds.values())).tolist()))==sum(map(len,seeds.values()))
    np.savez_compressed(out/'seeds.npz',**seeds)
    bundle=ROOT/'runs/cad_terrain_crossings_20261129/uc_flat_reference'
    field,sources=load_bundle(bundle,'uc');points={name:POINTS[name] for name in NAMES[1:]}
    grid=Grid(field,points);travel=np.zeros((9,9));routes=[]
    for i,name in enumerate(NAMES):
        start=SPAWN if i==0 else points[name].xy
        found=grid.routes(start,points)
        for j,key in enumerate(NAMES[1:],1):
            if key not in found:raise ValueError(f'No decision-grid proxy route {name}->{key}')
            r=found[key];travel[i,j]=r.eta_s
            routes.append(dict(start=name,goal=key,length_m=r.length_m,eta_s=r.eta_s,path_xy_m=r.path_xy_m))
    np.save(out/'travel.npy',travel)
    write_json(out/'routes.json',dict(evidence='static 0.4m disk decision-grid proxy, not ordinary planner or Nav2/MPPI',
        origin_xy=SPAWN,points={k:v.xy for k,v in points.items()},routes=routes,map_sources=sources,
        map_identity=vars(field.identity)))
    write_json(out/'manifest.json',dict(schema='uc_mission_preparation_v1',
        database_sha256=sha256(db),index_sha256=sha256(index),
        development=dict(games=50,streams=streams,rows=rows,positive_adjacent_hp_deltas=len(drops),
                         hp_loss_quantiles_at_400hp=qs,proxy_rate_clipping_hp_per_s=[4,30]),
        historical_use='development aggregate HP amplitude only; no actions or attack-source attribution; TDT untouched',
        synthetic_use='reuse UC layout identity and split as scenario RNG seed; no old reserve-arm features or labels',
        split_sizes={k:len(v) for k,v in seeds.items()},
        split_manifest_sha256=sha256(ROOT/'runs/inspection_grouped_dataset_20261123/manifest.json'),
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
            [ROOT/'configs/uc_mission_course_v1.json',ROOT/'rl_bt/uc_mission_learning.py',Path(__file__)]},
        output_sha256={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    prepare(parser.parse_args().out)
