"""Visual audit of static UC sight lines and every vertical surface layer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from rl_bt.layered_geometry import read_binary_stl
from rl_bt.mesh_navigation import MeshSurfaceQuery
from scripts.uc_standoff_demo import STRUCTURES


def plot(path):
    report=json.loads(path.read_text());triangles=read_binary_stl(report['mesh'])
    q=MeshSurfaceQuery(triangles);fig=plt.figure(figsize=(12,7),layout='constrained')
    grid=fig.add_gridspec(3,2,width_ratios=[1.1,1])
    top=fig.add_subplot(grid[:,0]);local=(triangles[:,:,0].max(1)>15)&(triangles[:,:,0].min(1)<21)
    local&=(triangles[:,:,1].max(1)>10)&(triangles[:,:,1].min(1)<14)
    selected=triangles[local];selected=selected[np.argsort(selected[:,:,2].mean(1))]
    collection=PolyCollection(selected[:,:,:2],array=selected[:,:,2].mean(1),
        cmap='terrain',clim=(0,2.2),edgecolors='none',rasterized=True)
    top.add_collection(collection);top.set(xlim=(15.5,21),ylim=(10,14),aspect='equal',
        xlabel='Simulator X (m)',ylabel='Simulator Y (m)',title='Original UC triangles and perimeter candidates')
    fig.colorbar(collection,ax=top,label='Triangle mean Z (m)',shrink=.55)
    target_xy=STRUCTURES['blue_outpost'];top.scatter(*target_xy,color='red',marker='x',s=40)
    top.annotate('Outpost',target_xy,xytext=(4,-12),textcoords='offset points')
    for index,p in enumerate(report['points'][:3]):
        xy=np.array(p['xy_m']);target=np.array(STRUCTURES[p['target']]);distance=p['horizontal_distance_m']
        top.plot([xy[0],target[0]],[xy[1],target[1]],'--',lw=1)
        top.scatter(*xy,s=30);top.annotate(p['name'],xy,xytext=(4,5),textcoords='offset points')
        axis=fig.add_subplot(grid[index,1]);xs=[];zs=[]
        for fraction in np.linspace(0,1,80):
            hits=q.vertical_hits(xy+(target-xy)*fraction)
            xs.extend([fraction*distance]*len(hits));zs.extend(hits[:,0])
        axis.scatter(xs,zs,s=3,color='.4',label='All mesh layers')
        cutoff=distance-.62
        axis.plot([0,cutoff],[p['support_z_m']+.22,p['selected_target_world_z_m']],color='tab:red',label='Selected sight segment')
        axis.axvspan(cutoff,distance,color='.85',zorder=0,label='Assumed structure footprint cutoff')
        axis.set(xlim=(0,distance),ylim=(0,2.3),xlabel='Horizontal distance from candidate (m)',
                 ylabel='World Z (m)',title=f"{p['name']}: source +0.22 m, target Z=0.85 m")
        if index==0:axis.legend(fontsize=7,loc='upper left')
    fig.suptitle('Static geometry audit only; height/range assumptions, no ballistic or hardware validation')
    fig.savefig(path.parent/'geometry_profiles.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--geometry',type=Path,required=True)
    plot(parser.parse_args().geometry)
