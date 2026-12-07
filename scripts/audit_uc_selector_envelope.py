"""Static footprint/height samples, separate from selector training admission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rl_bt.layered_geometry import read_binary_stl
from rl_bt.mesh_navigation import MeshSurfaceQuery,ReferenceEnvelope
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import digest


def audit(path):
    geometry=json.loads(path.read_text())
    reference_path=Path('configs/reference_robot_envelope.json')
    reference=json.loads(reference_path.read_text())
    query=MeshSurfaceQuery(read_binary_stl(geometry['mesh']))
    span=reference['nominal_span_m']
    # Wheel-to-hull approximation: upright full bounding box shifted 10 mm up.
    envelope=ReferenceEnvelope(span[0],span[1],reference['planning_height_m'],.01)
    samples=[];plane_samples=[]
    for p in geometry['points']:
        xy=np.asarray(p['xy_m']);stencil=[]
        for dx in [-.1,0,.1]:
            for dy in [-.1,0,.1]:
                at=xy+[dx,dy];hits=query.vertical_hits(at)
                near=hits[(np.abs(hits[:,0]-p['support_z_m'])<.035)&(hits[:,1]<=20.01)]
                if len(near):stencil.append([dx,dy,float(near[np.argmin(np.abs(near[:,0]-p['support_z_m'])),0])])
        stencil=np.asarray(stencil)
        fit=np.linalg.lstsq(np.column_stack((stencil[:,:2],np.ones(len(stencil)))),stencil[:,2],rcond=None)[0]
        a,b,height=fit;normal=np.array([-a,-b,1]);normal/=np.linalg.norm(normal)
        forward=np.array([1,0,a]);forward/=np.linalg.norm(forward)
        rotation=np.column_stack((forward,np.cross(normal,forward),normal))
        local_query=MeshSurfaceQuery((query.triangles-np.r_[xy,height])@rotation)
        for yaw in np.arange(0,360,30):
            check=query.probe_upright_pose(xy_m=p['xy_m'],support_z_m=p['support_z_m'],
                yaw_rad=float(np.deg2rad(yaw)),envelope=envelope,
                support_tolerance_m=.035,max_slope_deg=20.01,support_stencil=3)
            samples.append(dict(candidate_id=p['candidate_id'],name=p['name'],yaw_deg=int(yaw),**check))
            aligned=local_query.probe_upright_pose(xy_m=[0,0],support_z_m=0,
                yaw_rad=float(np.deg2rad(yaw)),envelope=envelope,
                support_tolerance_m=.035,max_slope_deg=20.01,support_stencil=3)
            plane_samples.append(dict(candidate_id=p['candidate_id'],name=p['name'],yaw_deg=int(yaw),
                estimated_plane_coefficients=fit.tolist(),**aligned))
    write_json(path.parent/'footprint_audit.json',dict(schema='uc_selector_static_envelope_v1',
        geometry_sha256=digest(path),reference_sha256=digest(reference_path),
        samples=samples,pass_count=sum(s['sampled_reference_pass'] for s in samples),
        terrain_plane_aligned_samples=plane_samples,
        terrain_plane_aligned_pass_count=sum(s['sampled_reference_pass'] for s in plane_samples),
        sample_count=len(samples),used_to_change_training_candidates=False,
        evidence='static sampled surface/support and upright box; not continuous sweep, wheel contact or Nav2',
        assumptions=['Approximate simulation envelope, not measured hardware.',
                     '10mm ground offset and 35mm support tolerance are test assumptions.',
                     'Twelve yaw samples do not certify all headings or dynamic roll/pitch.',
                     'Plane-aligned results assume a chassis tangent to the local fitted terrain, not measured attitude.']))
    print(json.dumps(dict(passes=sum(s['sampled_reference_pass'] for s in samples),total=len(samples),
        plane_aligned_passes=sum(s['sampled_reference_pass'] for s in plane_samples),
        failures=[dict(name=s['name'],yaw=s['yaw_deg'],reasons=s['reasons']) for s in samples if not s['sampled_reference_pass']])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True)
    audit(p.parse_args().geometry)
