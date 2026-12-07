"""Compare immediate vs delayed arrival in the same seeded open-base windows."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_advantage_episode import draw_world, opening, rollout
from rl_bt.uc_advantage_tasks import PUSH
from scripts.replay_inspection_planner_bridge import load_bundle
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_advantage_episode import compile_routes


def evaluate(snapshots, n, delay):
    records=[]
    for i in range(n):
        rng=np.random.default_rng(np.random.SeedSequence((295005,i)))
        side=i%2
        world=replace(draw_world(rng,"shift",side),base_hp=int(rng.choice((45,90,135,180))),
                      prior_other_control=int(rng.choice((0,40,65))))
        snap=snapshots[side]
        _, legal, _ = opening(snap,world)
        if not legal[-1]:
            continue
        _, old, _ = opening(snap,world,legacy_gate=True)
        picks=[]
        for wait in (0,delay):
            _, trace, terminal=rollout(snap,world,PUSH,with_terminal=True,start_delay_ticks=wait)
            finish=terminal.outcome.winner==side and terminal.outcome.reason=="base_destroyed"
            picks.append(dict(won=terminal.outcome.winner==side,finish=finish,at_ms=terminal.at_ms,
                              base_hp_left=trace[-1].enemy_base_hp,cancelled=any(t.cancelled for t in trace)))
        records.append(dict(index=i,legacy_admitted=old[-1],start_enemy_base_hp=world.base_hp,
                            immediate=picks[0],delayed=picks[1]))
    def wins(k):
        return sum(r[k]["won"] for r in records)
    paired=[r for r in records if r["immediate"]["finish"] and r["delayed"]["finish"]]
    return dict(schema="uc_finish_delay_stress_v1",scope="synthetic low-base-HP subset; excludes non-admitted opens",
                generated=n,admitted=len(records),extra_delay_s=delay,wins=[wins(k) for k in ("immediate","delayed")],
                finishes=[sum(r[k]["finish"] for r in records) for k in ("immediate","delayed")],
                current_only_finishes=sum(not r["legacy_admitted"] and r["immediate"]["finish"] for r in records),
                both_finish=len(paired),earlier_paired=sum(r["immediate"]["at_ms"]<r["delayed"]["at_ms"] for r in paired),
                median_paired_ms_saved=float(np.median([r["delayed"]["at_ms"]-r["immediate"]["at_ms"] for r in paired])) if paired else None,
                rows=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worlds",type=int,default=2048)
    p.add_argument("--delay",type=int,default=3)
    args=p.parse_args()
    if not 0<args.delay<24 or args.worlds<1:
        p.error("Expected a positive bounded delay and world count")
    field,source=load_bundle(BUNDLES["uc"],"uc")
    snapshots,_=compile_routes(field)
    result=evaluate(snapshots,args.worlds,args.delay)
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(dict(result,source=source),output,ensure_ascii=False,indent=2)
        output.write("\n")
    print({k:v for k,v in result.items() if k!="rows"})


if __name__=="__main__":
    main()
