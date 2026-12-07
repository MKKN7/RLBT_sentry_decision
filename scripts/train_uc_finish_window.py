"""Train and compare offline UC finish forecasts on BT-admitted approaches."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from rl_bt.inspection_grouped_dataset import sha256
from rl_bt.uc_advantage_episode import ACTIONS, DURATION, FOLDS, START_MS, draw_world, opening, rollout
from rl_bt.uc_advantage_tasks import PUSH
from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.run_cad_web import BUNDLES
from scripts.train_uc_advantage_episode import compile_routes
from scripts.train_uc_switch_value import SEEDS


SEED = 331_517
PUSH_ID = ACTIONS.index(PUSH)
# Exact HP levels differ between the stress families. Neither these levels
# nor the family identifier is an input; the usual received HP is.
HP_POOLS = ((45,90,135,210,315,500,820,1500), (55,125,160,245,395,575,950,1750),
            (50,100,175,260,425,640,1100,1900), (65,120,190,290,450,700,1180,2100))


def sample_windows(bank, sizes):
    values = {k: [] for k in ("x", "legal", "base", "outcome", "trace", "terminal_ms", "fold", "id")}
    attempts=[]
    for f,(fold,count) in enumerate(zip(FOLDS,sizes,strict=True)):
        used, attempt = 0, 0
        rng=np.random.default_rng(np.random.SeedSequence((SEED,f)))
        while used<count:
            if attempt>=count*100:
                raise RuntimeError(f"Insufficient BT-admitted {fold} worlds")
            side=used%2
            attempt+=1
            world=draw_world(rng,fold,side,base_hp_pool=HP_POOLS[f])
            # This suite asks what to choose when the opening is observed.
            # Future report gaps and protection changes remain unmodified.
            world=replace(world,delivery=((0,0,0,0),*world.delivery[1:]))
            snap=bank[side]
            baseline,legal,x=opening(snap,world)
            if not legal[PUSH_ID]:
                continue
            outcomes, facts, terminals = [], [], []
            for action, allowed in zip(ACTIONS,legal,strict=True):
                if not allowed:
                    outcomes.append(outcomes[0]); facts.append((-1,)*4); terminals.append(-1)
                    continue
                result,steps,t=rollout(snap,world,action,with_terminal=True)
                outcomes.append(result)
                facts.append((int(any(s.cancelled for s in steps)),sum(s.base_loss for s in steps),
                              steps[-1].enemy_base_hp,steps[-1].own_hp))
                terminals.append(t.at_ms)
            row=(x,legal,ACTIONS.index(baseline.action),outcomes,facts,terminals,f,(f,attempt))
            for k,v in zip(values,row,strict=True):
                values[k].append(v)
            used+=1
        attempts.append(attempt)
        print(f"{fold}: {used} eligible of {attempt}",flush=True)
    return {k:np.asarray(v,dtype=np.float32 if k=="x" else None) for k,v in values.items()},attempts


def targets(data):
    push=data["outcome"][:,PUSH_ID,0]
    hold=data["outcome"][:,0,0]
    finish=(push==1)&(data["trace"][:,PUSH_ID,2]==0)&(data["terminal_ms"][:,PUSH_ID]>=START_MS)
    haste=np.clip((DURATION-data["terminal_ms"][:,PUSH_ID])/(DURATION-START_MS),0,1)
    return (push.astype(np.int64)+1,hold.astype(np.int64)+1,finish.astype(np.float32),
            (finish*haste).astype(np.float32))


def join(a,b):
    return {k:np.concatenate((a[k],b[k])) for k in ("x","outcome","trace","terminal_ms")}


def fit(train, validation, eval_x, seed, checkpoint):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(train["x"].shape[1],32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,8))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.008)
    x,val_x=(torch.from_numpy(t["x"]) for t in (train,validation))
    y,val_y=(tuple(map(torch.from_numpy,targets(t))) for t in (train,validation))

    def loss(z,labels):
        p,h,f,early=labels
        predicted_finish=z[:,6].sigmoid()
        return (F.cross_entropy(z[:,:3],p)+F.cross_entropy(z[:,3:6],h)
                +F.binary_cross_entropy_with_logits(z[:,6],f)
                +2.*F.mse_loss(predicted_finish*z[:,7].sigmoid(),early))

    best=None
    # Equal full gradient-update budgets even with different train set sizes.
    for step in range(1,513):
        idx=torch.randint(len(x),(64,))
        total=loss(net(x[idx]),tuple(t[idx] for t in y))
        opt.zero_grad(); total.backward(); opt.step()
        if step%16==0:
            with torch.no_grad():
                score=loss(net(val_x),val_y).item()
            if best is None or score<best[0]:
                best=(score,step,{k:v.detach().clone() for k,v in net.state_dict().items()})
    net.load_state_dict(best[2]); torch.save(best[2],checkpoint)
    with torch.no_grad():
        z=net(torch.from_numpy(eval_x))
        p,h=z[:,:3].softmax(1),z[:,3:6].softmax(1)
        f=z[:,6].sigmoid()
        prediction=torch.stack((p[:,2]-p[:,0],h[:,2]-h[:,0],f,f*z[:,7].sigmoid()),1).numpy()
    return prediction,dict(val_loss=best[0],step=best[1],sha256=sha256(checkpoint))


def metrics(pool,pred):
    _,_,actual,haste=targets(pool)
    p=pred[:,2]
    positives=int(actual.sum())
    negatives=len(p)-positives
    auc=(rankdata(p)[actual==1].sum()-positives*(positives+1)/2)/(positives*negatives) if positives and negatives else None
    return dict(rows=len(p),finishes=positives,forecast_brier=float(np.mean((p-actual)**2)),
                finish_auc=float(auc) if auc is not None else None,
                early_finish_mse=float(np.mean((pred[:,3]-haste)**2)))


def readout(pool, pred, threshold):
    # BT stays in charge of admission. This trial can only veto PUSH to HOLD.
    action=pool["base"].copy()
    push=action==PUSH_ID
    score=pred[:,0]-pred[:,1]+.10*pred[:,2]+.08*pred[:,3]
    action[push & (score < -threshold)]=0
    if not pool["legal"][np.arange(len(action)),action].all():
        raise AssertionError("Unexpected action outside BT mask")
    i=np.arange(len(action))
    baseline_win=pool["outcome"][i,pool["base"],0]==1
    won=pool["outcome"][i,action,0]==1
    finish=won & (pool["trace"][i,action,2]==0)
    return dict(wins=int(won.sum()),wins_gained=int((won&~baseline_win).sum()),wins_lost=int((~won&baseline_win).sum()),
                base_finishes=int(finish.sum()),changes=int((action!=pool["base"]).sum()),
                mean_winning_time_s=float(pool["terminal_ms"][i[won],action[won]].mean()/1000) if won.any() else None)


def subset(data, mask):
    return {k:v[mask] for k,v in data.items()}


def experiment(snapshots, reference, out, sizes):
    torch.set_num_threads(1)
    stress,attempts=sample_windows(snapshots,sizes)
    normal_train=subset(reference,(reference["fold"]==0)&reference["legal"][:,PUSH_ID])
    window_train=subset(stress,stress["fold"]==0)
    validation=subset(stress,stress["fold"]==1)
    all_x=np.concatenate((reference["x"],stress["x"]))
    pools={}
    for prefix,data,offset in (("frozen",reference,0),("eligible",stress,len(reference["x"]))):
        for f,name in enumerate(FOLDS[1:],1):
            mask=data["fold"]==f
            pools[f"{prefix}_{name}"]=(subset(data,mask),np.flatnonzero(mask)+offset)
    outputs={}
    for label,train in (("uniform",normal_train),("finish_curriculum",join(normal_train,window_train))):
        dst=out/label; dst.mkdir()
        seeds=[]; preds=[]
        for seed in SEEDS:
            z,proof=fit(train,validation,all_x,seed,dst/f"{seed}.pt")
            preds.append(z); seeds.append(dict(seed=seed,**proof))
        pred=np.mean(preds,axis=0)
        cutoffs=(0.,.02,.05,.10,.20,.40,.80,float("inf"))
        bt={key:readout(d,pred[idx],float("inf")) for key,(d,idx) in pools.items()}
        candidates=[]
        for t in cutoffs:
            val={key:readout(pools[key][0],pred[pools[key][1]],t) for key in ("frozen_validation","eligible_validation")}
            no_regression=all(v["wins_lost"]==0 and v["base_finishes"]>=bt[k]["base_finishes"] for k,v in val.items())
            candidates.append((t,val,no_regression))
        cutoff,_,_=max(candidates,key=lambda v:(v[2],sum(z["wins_gained"] for z in v[1].values()),v[0]))
        report={}
        for key,(d,idx) in pools.items():
            ok=d["legal"][:,PUSH_ID]
            report[key]=dict(forecast=metrics(subset(d,ok),pred[idx][ok]),bt=bt[key],selected=readout(d,pred[idx],cutoff))
        outputs[label]=dict(train_rows=len(train["x"]),train_finishes=int(targets(train)[2].sum()),seeds=seeds,
            selected_threshold=cutoff if np.isfinite(cutoff) else None,results=report)
        np.savez_compressed(dst/"scores.npz",frozen=pred[:len(reference["x"])],eligible=pred[len(reference["x"]):])
        print(f"{label}: trained {len(train['x'])} rows",flush=True)
    np.savez_compressed(out/"eligible_replay.npz",**stress)
    return dict(schema="uc_finish_window_curriculum_v1",training="offline simulator-label value and finish heads, not online RL",
                legal_window_attempts=dict(zip(FOLDS,attempts,strict=True)),hp_pools=HP_POOLS,arms=outputs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bundle",type=Path,default=BUNDLES["uc"])
    p.add_argument("--train-windows",type=int,default=1024)
    p.add_argument("--eval-windows",type=int,default=320)
    a=p.parse_args()
    if min(a.train_windows,a.eval_windows)<20:
        p.error("Require at least 20 windows per split")
    old=json.loads((a.reference/"summary.json").read_text())
    prev=a.reference/"replay.npz"
    field,source=load_bundle(a.bundle.resolve(),"uc")
    if old["schema"]!="uc_advantage_episode_v3" or sha256(prev)!=old["replay_sha256"] or source!=old["map_provenance"]:
        raise ValueError("Frozen replay provenance mismatch")
    bank,_=compile_routes(field)
    a.out.mkdir(parents=True,exist_ok=False)
    with np.load(prev,allow_pickle=False) as data:
        result=experiment(bank,data,a.out,(a.train_windows,)+(a.eval_windows,)*3)
    if any(sha256(ROOT/r["path"])!=r["sha256"] for r in source.values()):
        raise ValueError("Map changed during training")
    with (a.out/"summary.json").open("x",encoding="utf-8") as out:
        json.dump(dict(result,reference_sha256=sha256(prev),map=source),out,ensure_ascii=False,allow_nan=False,indent=2)
        out.write("\n")


if __name__=="__main__":
    main()
