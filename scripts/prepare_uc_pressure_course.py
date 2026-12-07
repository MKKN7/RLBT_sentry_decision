"""New UC perimeter resource revision; frozen prior experiments remain intact."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from rl_bt.layered_geometry import read_binary_stl
from rl_bt.mesh_navigation import MeshSurfaceQuery, ReferenceEnvelope
from rl_bt.uc_mission_learning import NAMES
from rl_bt.uc_selector_geometry import TriangleSight, terrain_support
from scripts.prepare_uc_mission_course import write_json
from scripts.replay_inspection_planner_bridge import load_bundle
from scripts.uc_full_round_demo import Grid, Point, SPAWN
from scripts.uc_standoff_demo import POINTS, STRUCTURES
from scripts.uc_selector_experiment import digest


def local_plane(query,xy,support):
    samples=[]
    for dx in [-.1,0,.1]:
        for dy in [-.1,0,.1]:
            hits=query.vertical_hits(np.asarray(xy)+[dx,dy])
            near=hits[(np.abs(hits[:,0]-support)<.035)&(hits[:,1]<=20.01)]
            if len(near):samples.append([dx,dy,near[np.argmin(np.abs(near[:,0]-support)),0]])
    if len(samples)<6:raise ValueError('Insufficient local plane support')
    a=np.asarray(samples);fit=np.linalg.lstsq(np.c_[a[:,:2],np.ones(len(a))],a[:,2],rcond=None)[0]
    u,v,height=fit;normal=np.array([-u,-v,1]);normal/=np.linalg.norm(normal)
    forward=np.array([1,0,u]);forward/=np.linalg.norm(forward)
    rotation=np.column_stack((forward,np.cross(normal,forward),normal))
    return fit,rotation


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    previous=Path('runs/uc_selector_geometry_v2_20261206/geometry.json')
    geometry=json.loads(previous.read_text());mesh=Path(geometry['mesh'])
    query=MeshSurfaceQuery(read_binary_stl(mesh));sight=TriangleSight(query.triangles)
    geometry['schema']='uc_pressure_perimeter_geometry_v1'
    geometry['previous_geometry_sha256']=digest(previous)
    geometry['base_revision']=dict(old_xy=[22.3,7.5],new_xy=[22.7,7.1],
        reason='old base_b intersects slope lip in all tangent-plane heading samples')
    points={k:copy.copy(POINTS[k]) for k in NAMES[1:]}
    points['base_b']=Point('基地外围新静态候选',(22.7,7.1))
    points['front_n']=Point('前哨北侧调整候选',(19.65,12.52))
    geometry['front_n_revision']=dict(old_xy=[19.55,12.52],new_xy=[19.65,12.52],
        reason='old front_n fails four headings at the minus-8cm landing offset')
    envref=json.loads(Path('configs/reference_robot_envelope.json').read_text())
    envelope=ReferenceEnvelope(*envref['nominal_span_m'][:2],envref['planning_height_m'],.01)
    details=[]
    for p in geometry['points']:
        xy=np.asarray(points[p['name']].xy);z=terrain_support(query,xy)
        target=np.asarray(STRUCTURES[p['target']]);distance=float(np.linalg.norm(xy-target))
        endpoint=target+(xy-target)*.62/distance;probes=[]
        for h in [.18,.22,.26,.35,.50]:
            for tz in [.55,.65,.85,1.10,1.50,1.80]:
                for delta in [-.08,0.,.08]:
                    side=np.array([-(target-xy)[1],(target-xy)[0]])*delta/distance
                    hit=sight.first_hit(np.r_[xy+side,z+h],np.r_[endpoint,tz])
                    probes.append(dict(source_above_support_m=h,target_world_z_m=tz,
                        lateral_offset_m=delta,clear=hit is None,first_hit=hit))
        chosen=[v['clear'] for v in probes if v['source_above_support_m']==.22 and v['target_world_z_m']==p['selected_target_world_z_m']]
        fit,rotation=local_plane(query,xy,z)
        # Check a small landing neighbourhood as well as the nominal waypoint.
        local=MeshSurfaceQuery((query.triangles-np.r_[xy,fit[2]])@rotation)
        checks=[]
        for dx,dy in [(0,0),(.08,0),(-.08,0),(0,.08),(0,-.08)]:
            for yaw in np.deg2rad(np.arange(0,360,30)):
                check=local.probe_upright_pose(xy_m=[dx,dy],support_z_m=0,yaw_rad=float(yaw),
                    envelope=envelope,support_tolerance_m=.035,max_slope_deg=20.01,support_stencil=3)
                checks.append(dict(offset_xy=[dx,dy],yaw_rad=float(yaw),
                    passed=check['sampled_reference_pass'],reasons=check['reasons']))
        clear=float(np.mean(chosen));footprint_ok=all(v['passed'] for v in checks)
        p.update(xy_m=xy.tolist(),support_z_m=z,horizontal_distance_m=distance,
            target_minus_support_z_m=p['selected_target_world_z_m']-z,
            selected_height_clear_fraction=clear,geometry_eligible=bool(clear>=2/3 and 2.1<=distance<=3.6 and footprint_ok),
            probes=probes,footprint_neighbourhood_pass=footprint_ok)
        details.append(dict(name=p['name'],fit_plane=fit.tolist(),checks=checks,all_pass=footprint_ok))
    geometry['sampled_ray_count']=sum(len(p['probes']) for p in geometry['points'])
    geometry['footprint_checks']=details
    if not all(p['geometry_eligible'] for p in geometry['points']):
        write_json(out/'geometry_failed.json',geometry)
        raise ValueError('A proposed revised perimeter fails sampled geometry')
    write_json(out/'geometry.json',geometry)
    field,sources=load_bundle(Path('runs/cad_terrain_crossings_20261129/uc_flat_reference'),'uc')
    grid=Grid(field,points);travel=np.zeros((9,9));routes=[]
    for i,name in enumerate(NAMES):
        start=SPAWN if i==0 else points[name].xy
        found=grid.routes(start,points)
        for j,key in enumerate(NAMES[1:],1):
            if key not in found:raise ValueError(f'No static proxy route {name}->{key}')
            r=found[key];travel[i,j]=r.eta_s
            routes.append(dict(start=name,goal=key,length_m=r.length_m,eta_s=r.eta_s,path_xy_m=r.path_xy_m))
    np.save(out/'travel.npy',travel)
    xy=np.array([SPAWN,*[points[k].xy for k in NAMES[1:]]])
    # Extra mirrored stations represent the opposite approach, not a teleported ego.
    mirror_center=np.array([28.,16.00313187])
    extra=mirror_center-xy[[1,2,3,4,5,7]]
    stations=np.concatenate((xy,extra))
    # AI motion is a station/ETA abstraction. Only the ego's 9x9 table is grid-routed.
    ai_eta=np.linalg.norm(stations[:,None]-stations[None,:],axis=-1)/1.35+1.5
    np.fill_diagonal(ai_eta,0)
    ai_eta[:9,:9]=travel
    # The 'continue' pseudo-candidate is not a physical AI destination.
    ai_eta[:,0]=np.linalg.norm(stations-stations[0],axis=-1)/1.35+1.5;ai_eta[0,0]=0
    np.savez_compressed(out/'stations.npz',xy=stations,eta=ai_eta)
    write_json(out/'routes.json',dict(evidence='ego static 0.4m disk grid route proxy; no Nav2/MPPI or physical contact',
        origin_xy=SPAWN,points={k:list(p.xy) for k,p in points.items()},routes=routes,map_sources=sources,
        ai_motion='station-to-station ETA; extra mirrored stations use planar distance proxy, not certified ordinary paths'))
    prepared=Path('runs/uc_tempo_course_v4_20261206')
    write_json(out/'course.json',json.loads((prepared/'config.json').read_text()))
    write_json(out/'manifest.json',dict(schema='uc_pressure_preparation_v1',
        mesh_sha256=digest(mesh),previous_course_manifest_sha256=digest(prepared/'manifest.json'),
        robot_envelope_sha256=digest('configs/reference_robot_envelope.json'),
        source_sha256={p:digest(p) for p in ['scripts/prepare_uc_pressure_course.py','rl_bt/uc_selector_geometry.py','rl_bt/mesh_navigation.py']},
        output_sha256={p.name:digest(p) for p in out.iterdir() if p.is_file()},
        dynamic_clearance_certified=False,real_combat_range_calibrated=False))
    print(json.dumps(dict(stage='geometry_prepared',out=str(out),rays=geometry['sampled_ray_count'],
        footprints=sum(len(x['checks']) for x in details),base_xy=points['base_b'].xy)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
