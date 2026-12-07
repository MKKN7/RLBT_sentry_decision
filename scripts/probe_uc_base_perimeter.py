"""Read-only static alternative-site probe; never rewrites frozen task routes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rl_bt.layered_geometry import read_binary_stl
from rl_bt.mesh_navigation import MeshSurfaceQuery,ReferenceEnvelope
from rl_bt.uc_selector_geometry import TriangleSight,terrain_support
from scripts.prepare_uc_mission_course import write_json
from scripts.uc_selector_experiment import digest
from scripts.uc_standoff_demo import STRUCTURES


def probe(geometry_path):
    geometry=json.loads(geometry_path.read_text());query=MeshSurfaceQuery(read_binary_stl(geometry['mesh']))
    sight=TriangleSight(query.triangles);target=np.asarray(STRUCTURES['blue_base'])
    reference=json.loads(Path('configs/reference_robot_envelope.json').read_text())
    envelope=ReferenceEnvelope(*reference['nominal_span_m'][:2],reference['planning_height_m'],.01)
    rows=[]
    for x,y in [(22.1,7.1),(22.3,7.1),(22.5,7.1),(22.7,7.1),(22.5,7.4),(22.7,7.4),(22.9,7.4),(22.9,7.0)]:
        xy=np.array([x,y]);z=terrain_support(query,xy);stencil=[]
        for dx in [-.1,0,.1]:
            for dy in [-.1,0,.1]:
                at=xy+[dx,dy];hits=query.vertical_hits(at)
                near=hits[(np.abs(hits[:,0]-z)<.035)&(hits[:,1]<=20.01)]
                if len(near):stencil.append([dx,dy,near[np.argmin(np.abs(near[:,0]-z)),0]])
        stencil=np.array(stencil);fit=np.linalg.lstsq(np.c_[stencil[:,:2],np.ones(len(stencil))],stencil[:,2],rcond=None)[0]
        a,b,height=fit;normal=np.array([-a,-b,1]);normal/=np.linalg.norm(normal)
        forward=np.array([1,0,a]);forward/=np.linalg.norm(forward)
        rotation=np.column_stack((forward,np.cross(normal,forward),normal))
        local=MeshSurfaceQuery((query.triangles-np.r_[xy,height])@rotation)
        checks=[local.probe_upright_pose(xy_m=[0,0],support_z_m=0,yaw_rad=float(yaw),envelope=envelope,
            support_tolerance_m=.035,max_slope_deg=20.01,support_stencil=3)
            for yaw in np.deg2rad(np.arange(0,360,30))]
        distance=float(np.linalg.norm(xy-target));endpoint=target+(xy-target)*.62/distance
        visible=sight.first_hit([x,y,z+.22],[*endpoint,.65]) is None
        rows.append(dict(xy_m=xy.tolist(),support_z_m=z,distance_m=distance,
            sampled_pass_count=sum(v['sampled_reference_pass'] for v in checks),sample_count=len(checks),
            sight_clear=visible,all_samples_pass=all(v['sampled_reference_pass'] for v in checks),
            fit_plane=fit.tolist(),details=checks))
    write_json(geometry_path.parent/'base_alternative_static_probe.json',dict(points=rows,
        original_geometry_sha256=digest(geometry_path),used_for_training=False,routes_recomputed=False,
        source_sha256=digest(Path(__file__)),hardware_feasibility_certified=False,
        interpretation='Tangent-to-terrain static box and single sight assumption only; ordinary/Nav2 routes and dynamic contact still required.'))
    print(json.dumps([{k:v for k,v in r.items() if k not in ['details','fit_plane']} for r in rows]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True)
    probe(p.parse_args().geometry)
