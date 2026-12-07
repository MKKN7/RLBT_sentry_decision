"""Pre-register new tempo course without reopening the old final-test scenarios."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import numpy as np
from rl_bt.inspection_grouped_dataset import sha256
from scripts.prepare_uc_mission_course import write_json,ROOT


def prepare(out,config_path=ROOT/'configs/uc_tempo_course_v1.json'):
    out.mkdir(parents=True,exist_ok=False)
    old=ROOT/'runs/uc_mission_course_v3_20261205'
    for name in ['routes.json','travel.npy']:shutil.copy2(old/name,out/name)
    with np.load(old/'seeds.npz') as raw:train=raw['train'];dev=raw['dev']
    # Fresh RNG scenarios on the same UC map, not new physical map layouts.
    final=np.array([int(hashlib.sha256(f'uc-tempo-final-v1:{i}'.encode()).hexdigest()[:15],16)
                    for i in range(3072)],dtype=np.int64)
    assert not set(final.tolist())&set(np.r_[train,dev].tolist())
    np.savez_compressed(out/'seeds.npz',train=train,dev=dev,test=final)
    db=ROOT/'runs/uc_map_and_dataset_audit_20261205/rmuc_2026_region_dataset.sqlite'
    index=ROOT/'runs/uc_map_and_dataset_audit_20261205/sentry_splits.json'
    folds=json.loads(index.read_text())
    old_manifest=json.loads((old/'manifest.json').read_text())
    assert sha256(db)==old_manifest['database_sha256'] and sha256(index)==old_manifest['index_sha256']
    excluded={tuple(r['series']) for name in ['tdt_holdout','development_candidates'] for r in folds[name]}
    groups={};drops=[];teams=Counter();rows=0
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
        matches=con.execute('SELECT game_id,赛区,场次号 FROM matches').fetchall()
        additional_train=[];additional_dev=[]
        for game,region,series in matches:
            if (region,series) in excluded:continue
            digest=hashlib.sha256(f'additional-uc-v1:{region}:{series}'.encode()).hexdigest()
            (additional_dev if int(digest[:8],16)%5==0 else additional_train).append(game)
        originals=[r['game_id'] for r in folds['development_candidates']]
        allowed=originals+additional_train
        marks=','.join('?'*len(allowed))
        raw=con.execute(f'SELECT game_id,学校名,robot_id,时刻秒,当前血量,最大血量 FROM timeseries '
            f'WHERE 机器人类型=? AND game_id IN ({marks}) ORDER BY game_id,学校名,robot_id,时刻秒',('哨兵',*allowed)).fetchall()
        rows=len(raw)
        for item in raw:teams[item[1]]+=1
        assert '东北大学' not in teams
        for a,b in zip(raw,raw[1:]):
            if (a[:3]==b[:3] and b[3]-a[3]==1 and a[4] is not None and b[4] is not None
                    and a[5] and b[5]==a[5] and 0<b[4]<a[4]<=a[5]):
                drops.append((a[4]-b[4])/a[5]*400)
    config=json.loads(config_path.read_text())
    config['development_damage_hp_per_s']=np.clip(np.quantile(drops,[.25,.5,.75]),4,30).tolist()
    write_json(out/'config.json',config)
    write_json(out/'historical_use.json',dict(database_sha256=sha256(db),index_sha256=sha256(index),
        original_development_games=originals,additional_train_games=additional_train,additional_dev_games=additional_dev,
        training_telemetry_rows=rows,schools=len(teams),rows_by_school=dict(teams),positive_hp_delta_samples=len(drops),
        normalized_hp_delta_quantiles=np.quantile(drops,[.25,.5,.75]).tolist(),
        scope='aggregate HP amplitude only; no outcomes, actions or unexecuted-action labels; whole-series additional split',
        tdt_train_rows=0,tdt_reserved_games=[r['game_id'] for r in folds['tdt_holdout']]))
    sources=[str(config_path.relative_to(ROOT)),'rl_bt/uc_tempo_learning.py','rl_bt/uc_tempo_observation.py',
             'rl_bt/uc_tempo_runtime.py','scripts/prepare_uc_tempo.py']
    write_json(out/'manifest.json',dict(schema='uc_tempo_preparation_v1',
        split_sizes=dict(train=len(train),dev=len(dev),test=len(final)),
        previous_final_scenarios_used=False,final_scenarios='fresh pre-registered RNG identities on same fixed UC route graph',
        outputs_sha256={p.name:sha256(p) for p in out.iterdir() if p.is_file()},
        sources_sha256={p:sha256(ROOT/p) for p in sources}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/uc_tempo_course_v1.json')
    a=p.parse_args();prepare(a.out,a.config.resolve())
