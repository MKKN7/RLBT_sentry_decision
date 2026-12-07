"""Triangle-exact static sight probes; no convex hull or firing interface.

The target footprint cutoff and source/target heights are explicit assumptions.
Passing a sampled ray is neither a hit model nor a hardware feasibility proof.
"""
from __future__ import annotations

import numpy as np


class TriangleSight:
    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, float)
        if (self.triangles.ndim != 3 or self.triangles.shape[1:] != (3, 3)
                or not np.isfinite(self.triangles).all()):
            raise ValueError('Finite triangles required')
        self.lower = self.triangles.min(1)
        self.upper = self.triangles.max(1)

    def first_hit(self, start, end):
        """Two-sided Moller-Trumbore, including vertical triangles."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        if start.shape != (3,) or end.shape != (3,) or not np.isfinite([start, end]).all():
            raise ValueError('Finite XYZ segment required')
        delta = end - start
        if np.linalg.norm(delta) <= 1e-9:
            raise ValueError('Nonzero segment required')
        hitbox = ((self.lower <= np.maximum(start, end) + 1e-8)
                  & (self.upper >= np.minimum(start, end) - 1e-8)).all(1)
        ids = np.flatnonzero(hitbox)
        tri = self.triangles[ids]
        a, e1, e2 = tri[:, 0], tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        h = np.cross(delta, e2)
        det = np.einsum('ij,ij->i', e1, h)
        valid = np.abs(det) > 1e-12
        inv = np.zeros_like(det); inv[valid] = 1/det[valid]
        s = start-a
        u = inv*np.einsum('ij,ij->i', s, h)
        q = np.cross(s, e1)
        v = inv*(q@delta)
        t = inv*np.einsum('ij,ij->i', e2, q)
        valid &= (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8) & (t > 1e-7) & (t < 1-1e-7)
        if not valid.any():
            return None
        eligible = np.flatnonzero(valid)
        i = eligible[t[eligible].argmin()]
        return dict(face=int(ids[i]), fraction=float(t[i]), xyz=(start+t[i]*delta).tolist())


def terrain_support(query, xy):
    """Select the upper near-carpet hit, not ground at z=0 or a high platform.

    The range is specific to the copied, already transformed UC mesh. A missing
    or ambiguous layer is an error, never silently replaced by height zero.
    """
    hits = query.vertical_hits(xy)
    eligible = hits[(hits[:, 0] > .08) & (hits[:, 0] < .36) & (hits[:, 1] <= 20.01)]
    if not len(eligible):
        raise ValueError(f'No declared near-carpet support at {xy}')
    return float(eligible[:, 0].max())


def geometry_features(report):
    """Append-only columns: distance/4, height delta, LOS fraction, valid."""
    result = np.zeros((9, 4), np.float32)
    allowed = np.ones(9, bool)
    for point in report['points']:
        i = point['candidate_id']
        result[i] = (point['horizontal_distance_m']/4, point['target_minus_support_z_m'],
                     point['selected_height_clear_fraction'], point['geometry_eligible'])
        allowed[i] = point['geometry_eligible']
    return result, allowed
