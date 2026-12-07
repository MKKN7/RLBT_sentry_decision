"""Export the revised UC game replay and its frozen decision trace."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from PIL import ImageDraw

from scripts.render_uc_full_round_demo import (AMBER, BLUE, Canvas, DEFAULT_MAP, FAINT, LINE, MINT, MUTED, RED,
                                              SURFACE, WHITE, Y, clock, lines, make_video, sample, text)
from scripts.replay_inspection_planner_bridge import load_bundle
from scripts.uc_standoff_demo import END, FRONT, HOLD, OWN_SUPPLY, POINTS, STRUCTURES, TICK, replay


DEFAULT_SEED = 145


class StandoffCanvas(Canvas):
    def __init__(self, field, main, other, alert_at):
        super().__init__(field,main,other,points=POINTS)
        self.contact_label="模拟可见对手"
        self.alert_at=alert_at
        self.actors_labels={a["name"]:a["role"] for a in main["actors"]}
        self.timeline=((0,"开局前压"),(main["outpost_destroyed_at"],"拆哨后改点"),(68_000,"回补再出站"),
                       (125_000,"前沿博弈"),(alert_at,"告警回防"),(306_000,"报文断流"),(END,"结算"))
        d=ImageDraw.Draw(self.still)
        d.rounded_rectangle((45,Y+14,462,Y+49),7,fill="#0D1B2B",outline=LINE)
        text(d,(56,Y+23),"UC CAD 栅格 · 柱形是建筑，空心点是站位",15,MUTED,bold=True)

    def point_marks(self,d,chosen,frame):
        labels={OWN_SUPPLY:(-9,10,"rt"),"guard":(-8,15,"rt"),"out_r":(-8,-16,"rt"),
                "base_b":(10,12,"lt"),"wing_rn":(-7,-22,"rt"),"wing_rs":(-9,16,"rt"),
                "mid_n":(-7,-21,"rt"),"mid_s":(10,14,"lt"),"wing_bs":(8,16,"lt"),"ridge":(10,16,"lt"),
                "high_b":(-9,-19,"rt"),"high_r":(10,9,"lt")}
        for k,(x0,y0) in STRUCTURES.items():
            side=int(k.startswith("blue"))
            color=BLUE if side else RED
            is_outpost=k.endswith("outpost")
            on=not is_outpost or frame["outpost"][side]>0
            if not on: color=FAINT
            x,y=self.mapxy((x0,y0))
            d.polygon([(x-12,y-8),(x,y-15),(x+12,y-8),(x+12,y+8),(x,y+15),(x-12,y+8)],fill="#0B1929",outline=color,width=2)
            d.rectangle((x-3,y-9,x+3,y+7),fill=color)
            name=("蓝" if side else "红")+("前哨站" if is_outpost else "基地")
            if is_outpost and not on: name+= " · 已归零"
            text(d,(x,y-37),name,17,color,bold=True,anchor="mt",stroke=2)
        for k,p in POINTS.items():
            chosen_here=k==chosen
            color=MINT if chosen_here else "#83A4BA"
            x,y=self.dot(d,p.xy,5,"#0B1D2C",color,2)
            if chosen_here:
                self.dot(d,p.xy,15,None,MINT,2)
            if k in FRONT:
                if chosen_here:
                    self.path(d,[p.xy,STRUCTURES["blue_outpost"]],AMBER,2,True)
                    text(d,(x+24,y-7),f"低地站位  {math.dist(p.xy,STRUCTURES['blue_outpost']):.2f} m",16,MINT,bold=True,stroke=2)
                continue
            if k in labels or chosen_here:
                dx,dy,a=labels.get(k,(9,-15,"lt"))
                text(d,(x+dx,y+dy),p.label,16 if chosen_here else 13,color,bold=chosen_here,anchor=a,stroke=2)

    def details(self,d,t,f,decision):
        super().details(d,t,f,decision)
        x=1130
        d.rectangle((1124,Y+477,1559,Y+482),fill=SURFACE)
        d.rectangle((1122,Y+486,1560,Y+self.mh-9),fill=SURFACE)
        posture="小陀螺开启" if f["spin"] else "普通姿态"
        if f["contact"] is not None:
            posture+="  /  接触压力持续"
        text(d,(x,Y+490),posture,17,AMBER if f["spin"] else MUTED,bold=f["spin"])
        text(d,(x,Y+524),f"蓝侧前哨状态   {f['outpost'][1]:,} HP",20,BLUE if f['outpost'][1] else MINT,bold=True)
        text(d,(x,Y+557),"双方步兵：上台通道　重装：装配代理",15,FAINT)

    def draw(self,t,*,pair=False):
        img=super().draw(t,pair=pair)
        idx=min(len(self.ego)-1,t//TICK)
        f=self.replay["frames"][idx]
        if f["spin"] and t<END:
            d=ImageDraw.Draw(img)
            x,y=self.mapxy(sample(self.ego,t))
            angle=t*0.30%360
            for offset in (0,180):
                d.arc((x-25,y-25,x+25,y+25),angle+offset,angle+offset+112,fill=AMBER,width=4)
        if 5000<t<44_000:
            d=ImageDraw.Draw(img)
            for actor in self.replay["actors"]:
                role=self.actors_labels[actor["name"]]
                if role in ("heavy","step"):
                    x,y=self.mapxy(sample(actor["xy"],t))
                    color=BLUE if actor["team"] else RED
                    text(d,(x-10,y-17),"重装" if role=="heavy" else "上台步兵",12,color,anchor="rt",stroke=2)
        return img

    def pair(self,d,f):
        x=1130; b=self.alternate["frames"][self.alert_at//TICK]
        text(d,(x,Y+22),f"{clock(self.alert_at)}  /  同轨迹分支",19,AMBER,bold=True)
        text(d,(x,Y+66),"基地告警改变下一步",29,WHITE,bold=True)
        text(d,(x,Y+174),"收到告警",18,MUTED)
        text(d,(x,Y+217),"转向红基地外侧防守",25,MINT,bold=True)
        text(d,(x,Y+316),"同一局面只遮掉告警",18,MUTED)
        text(d,(x,Y+359),f"{self.site_label(b['target'])}",25,AMBER,bold=True)
        lines(d,(x,Y+497),"对照使用同一个初始局和对手计划，告警前各帧一致。",407,19,FAINT)

    def final(self,d,f):
        x=1130
        text(d,(x,Y+21),"07:00  /  模拟裁判结算",18,MUTED,bold=True)
        winner=self.replay["outcome"]["winner"]
        team="红方胜" if winner==0 else "蓝方胜" if winner==1 else "平 / 待结算"
        text(d,(x,Y+69),team,43,RED if winner==0 else BLUE,bold=True)
        reason={"control":"控制度", "damage":"攻击伤害积分"}.get(self.replay["outcome"]["reason"],"规则账本")
        text(d,(x,Y+164),f"结算项：{reason}",23,MUTED)
        unique=len({e['target'] for e in self.replay['events'] if e['kind']=='arrive'})
        text(d,(x,Y+223),f"{unique} 个到达点 · 随机阵容种子 {self.replay['seed']}",22,MINT,bold=True)
        text(d,(x,Y+322),"历史资料：TDT 整场留出",20,WHITE,bold=True)
        lines(d,(x,Y+365),"2026 赛事附件已分出 8 场 18 局，仅用于历史对照。这里展示的是 2027 地图的合成局。",410,20,MUTED)
        lines(d,(x,Y+510),"没有复刻真实自瞄、开火、步兵上台或重装装配控制。",410,17,FAINT)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,default=DEFAULT_MAP)
    cli.add_argument("--seed",type=int,default=DEFAULT_SEED)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--trace",type=Path,required=True)
    cli.add_argument("--preview",type=Path)
    args=cli.parse_args()
    for path in (args.out,args.trace,args.preview):
        if path and path.exists(): raise FileExistsError(path)
    field,sources=load_bundle(args.bundle.resolve(),"uc")
    main,other=replay(field,args.seed),replay(field,args.seed,omit_home_alert=True)
    alert_at=next(d["t"] for d in main["decisions"] if d["alarm"] and d["choice"]=="guard")
    if (main["frames"][:alert_at//TICK]!=other["frames"][:alert_at//TICK]
            or other["frames"][alert_at//TICK]["target"]=="guard"):
        raise ValueError("Alert pair does not share a prefix and branch at an alert")
    if main["outpost_destroyed_at"] is None:
        raise ValueError("Opening must include observed outpost completion")
    args.trace.parent.mkdir(parents=True,exist_ok=True)
    with args.trace.open("x",encoding="utf-8") as out:
        json.dump(dict(schema="uc_standoff_demo_v2",simulation_only=True,map=asdict(field.identity),
            sources=sources,structures=STRUCTURES,points={k:asdict(p) for k,p in POINTS.items()},
            alert_at_ms=alert_at,replay=main,without_alert=other),out,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    canvas=StandoffCanvas(field,main,other,alert_at)
    # The shared writer jumps to the input comparison at the very end.
    old_draw=canvas.draw
    canvas.draw=lambda t, *, pair=False: old_draw(alert_at if pair else t,pair=pair)
    if args.preview:
        args.preview.parent.mkdir(parents=True,exist_ok=True)
        canvas.draw(max(0,main["outpost_destroyed_at"]-2500)).save(args.preview)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    first_recovery=next(d["t"] for d in main["decisions"] if d["choice"]==OWN_SUPPLY)
    make_video(canvas,args.out,slow_before_ms=80_000,highlights=(main["outpost_destroyed_at"],first_recovery,alert_at))
    print(args.out)


if __name__=="__main__":
    main()
