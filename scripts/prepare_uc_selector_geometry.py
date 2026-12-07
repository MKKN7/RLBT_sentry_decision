"""Probe the selected original UC triangle mesh, preserving concave geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_bt.layered_geometry import read_binary_stl
from rl_bt.mesh_navigation import MeshSurfaceQuery
from rl_bt.uc_selector_geometry import TriangleSight, terrain_support
from scripts.uc_standoff_demo import POINTS, STRUCTURES


def prepare(mesh, out):
    out.mkdir(parents=True, exist_ok=False)
    triangles = read_binary_stl(mesh)
    sight, query = TriangleSight(triangles), MeshSurfaceQuery(triangles)
    heights = [.18, .22, .26, .35, .50]
    targets = [.55, .65, .85, 1.10, 1.50, 1.80]
    rows = []
    for candidate, name, target_name, target_height in [
        (1, 'front_n', 'blue_outpost', .85), (2, 'front_e', 'blue_outpost', .85),
        (3, 'front_s', 'blue_outpost', .85), (8, 'base_b', 'blue_base', .65)]:
        xy = np.asarray(POINTS[name].xy); target = np.asarray(STRUCTURES[target_name])
        support = terrain_support(query, xy)
        distance = float(np.linalg.norm(xy-target))
        # Endpoint stops before assumed structure footprint, rather than deleting
        # every mesh face belonging to a structure or flattening to occupancy.
        endpoint = target + (xy-target)*(.62/distance)
        probes = []
        for height in heights:
            for target_z in targets:
                for offset in [-.08, 0., .08]:
                    side = np.array([-(target-xy)[1], (target-xy)[0]])/distance*offset
                    origin = np.r_[xy+side, support+height]
                    end = np.r_[endpoint, target_z]
                    hit = sight.first_hit(origin, end)
                    probes.append(dict(source_above_support_m=height, target_world_z_m=target_z,
                                       lateral_offset_m=offset, clear=hit is None, first_hit=hit))
        # Low turtle-like origin .22 m; target height is an engineering fixture.
        selected = [p for p in probes if p['source_above_support_m'] == .22
                    and p['target_world_z_m'] == target_height]
        clear = float(np.mean([p['clear'] for p in selected]))
        rows.append(dict(candidate_id=candidate, name=name, xy_m=xy.tolist(), target=target_name,
                         support_z_m=support, horizontal_distance_m=distance,
                         target_minus_support_z_m=target_height-support,
                         selected_target_world_z_m=target_height, selected_height_clear_fraction=clear,
                         geometry_eligible=bool(2.1 <= distance <= 3.6 and clear >= 2/3), probes=probes))
    report = dict(schema='uc_static_triangle_sight_v1', mesh=str(mesh),
                  mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(), triangles=len(triangles),
                  coordinate_transform='none; already transformed simulator world metres',
                  project_simulator_builder='assets/navigation_reference/source/mid360_mujoco/model.py',
                  selected_source_above_support_m=.22, target_footprint_cutoff_m=.62,
                  assumed_near_range_band_m=[2.1, 3.6], points=rows,
                  range_is_empirically_calibrated=False, target_heights_are_measured=False,
                  source_is_measured_muzzle=False, dynamic_contact_or_nav2_evidence=False,
                  caveats=['Triangle sight, not ballistic clearance or hit probability.',
                           'Height and footprint assumptions require hardware/registered demo calibration.',
                           'No dynamic robot occluders; near-carpet support selection is map-specific.',
                           'Historical 2026 positions are not registered to this 2027 world.',
                           'No firing/aim/velocity interface; static task-candidate evidence only.'])
    (out/'geometry.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps([{k: p[k] for k in ['name', 'support_z_m', 'horizontal_distance_m',
                     'selected_height_clear_fraction', 'geometry_eligible']} for p in rows], indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', type=Path, default=Path('assets/navigation_reference/uc_original/field.stl'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); prepare(a.mesh, a.out)
