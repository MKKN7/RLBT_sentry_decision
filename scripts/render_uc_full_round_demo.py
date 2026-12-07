"""Render the full UC decision replay directly to MP4; no browser or web output."""

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.replay_inspection_planner_bridge import ROOT, load_bundle
from scripts.uc_full_round_demo import CLEARANCE_M, DOCK_SPEED, END, HOLD, OWN_SUPPLY, POINTS, SPEED, TICK, Grid, movie_replay


DEFAULT_MAP = ROOT/"runs/uc_utility_shadow_map_snapshot_20261203"
FACE = Path("/usr/share/fonts/opentype/noto")
W, H = 1600, 900
FPS = 16
X, Y, MAP_W = 28, 155, 1058
BG, SURFACE, LINE = "#09111C", "#101E2E", "#30445A"
WHITE, MUTED, FAINT = "#F1F5FB", "#AEC1D8", "#7F9AB6"
RED, BLUE, MINT, AMBER = "#FF9EA4", "#8BC8FF", "#65F0D2", "#FFD28C"


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype(str(FACE/("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")), size, index=2)


def text(d, xy, s, size=19, color=WHITE, *, bold=False, anchor="lt", stroke=0):
    d.text(xy, s, font=font(size,bold), fill=color, anchor=anchor, stroke_width=stroke, stroke_fill="#101822")


def lines(d, xy, s, width, size=19, color=MUTED):
    row, rows = "", []
    for ch in s:
        if row and d.textlength(row+ch,font=font(size))>width:
            rows.append(row); row=""
        row += ch
    rows.append(row)
    for i,r in enumerate(rows):
        text(d,(xy[0],xy[1]+i*(size+10)),r,size,color)


def clock(ms):
    return f"{int(ms)//60_000:02d}:{int(ms)//1000%60:02d}"


def label(k):
    return "保持" if k==HOLD else POINTS[k].label


def sample(values, t):
    i=min(len(values)-1,int(t//TICK)); j=min(i+1,len(values)-1)
    p=(t-i*TICK)/TICK
    return tuple((1-p)*a+p*b for a,b in zip(values[i],values[j]))


class Canvas:
    def __init__(self, field, replay, alternate, *, points=POINTS):
        self.replay, self.alternate = replay, alternate
        self.points=points
        self.contact_label="雷达提示"
        self.ego=[f["xy"] for f in replay["frames"]]
        self.scale=MAP_W/(field.occupancy_xy.shape[0]*field.resolution_m)
        self.mh=round(field.occupancy_xy.shape[1]*field.resolution_m*self.scale)
        self.origin=field.origin_xy_m
        self.timeline=((0,"开局"),(76_000,"前压"),(104_000,"避让"),(132_000,"回防"),(196_000,"大符"),
                       (254_000,"回补"),(306_000,"断流"),(341_000,"轮转"),(END,"结算"))
        occ=field.occupancy_xy.T[::-1]
        z=field.support_z_xy_m.T[::-1]
        levels=np.nan_to_num((z-.09)*29,nan=0).clip(0,18).astype(np.uint8)
        raster=np.stack([19+levels,36+levels,54+levels],axis=-1)
        raster[occ>0]=[52,70,89]
        raster[occ<0]=[12,22,34]
        terrain=Image.fromarray(raster).resize((MAP_W,self.mh),Image.Resampling.NEAREST)
        still=Image.new("RGB",(W,H),BG); still.paste(terrain,(X,Y)); d=ImageDraw.Draw(still)
        for x in range(2,28,2):
            u,_=self.mapxy((x,0)); d.line((u,Y,u,Y+self.mh),fill="#304255",width=1)
        for y in range(2,16,2):
            _,v=self.mapxy((0,y)); d.line((X,v,X+MAP_W,v),fill="#304255",width=1)
        d.rectangle((X,Y,X+MAP_W,Y+self.mh),outline=LINE,width=2)
        d.rounded_rectangle((1110,Y,1572,Y+self.mh),radius=15,fill=SURFACE,outline=LINE,width=2)
        d.line((1127,Y+146,1554,Y+146),fill=LINE,width=1)
        d.line((1127,Y+293,1554,Y+293),fill=LINE,width=1)
        d.line((1127,Y+480,1554,Y+480),fill=LINE,width=1)
        text(d,(28,22),"ROBOMASTER UC   /   DECISION REPLAY",17,MINT,bold=True)
        text(d,(28,48),"哨兵全图选点 · 一局到底",42,bold=True)
        text(d,(30,109),f"7 分钟模拟裁判账本  /  {len(points)} 个全图点位  /  1 台自适应哨兵＋7 台脚本地面车",17,MUTED)
        text(d,(1570,124),"合成对局 · 决策层回放",16,AMBER,anchor="rt")
        d.rounded_rectangle((45,Y+14,355,Y+49),7,fill="#0D1B2B",outline=LINE)
        text(d,(56,Y+23),"UC CAD 栅格    ·    解说全图视角",16,MUTED,bold=True)
        text(d,(X+14,Y+self.mh-51),"● 红方脚本",15,RED,bold=True,stroke=2)
        text(d,(X+120,Y+self.mh-51),"● 蓝方脚本",15,BLUE,bold=True,stroke=2)
        text(d,(X+226,Y+self.mh-51),"◎ 哨兵",15,MINT,bold=True,stroke=2)
        text(d,(X+303,Y+self.mh-51),"实线：选中路线    虚线：备选",15,MUTED,stroke=2)
        xscale=X+24
        d.line((xscale,Y+self.mh-15,xscale+2*self.scale,Y+self.mh-15),fill=MUTED,width=2)
        text(d,(xscale+2*self.scale+7,Y+self.mh-23),"2 m",13,MUTED,stroke=1)
        text(d,(X+MAP_W-14,Y+self.mh-25),"静态栅格简化运动 · 非 MPPI 实测",14,MUTED,anchor="rt",stroke=2)
        text(d,(28,H-29),"编排态势与规则排序 · 轨迹独立按栅格计算；图中脚本真值不传入策略。非实机或已训练全场策略。",15,FAINT)
        self.still=still

    def mapxy(self,p):
        return (X+(p[0]-self.origin[0])*self.scale,Y+self.mh-(p[1]-self.origin[1])*self.scale)

    def site_label(self,k):
        return "保持" if k==HOLD else self.points[k].label

    def path(self,d,path,color,width=3,dotted=False):
        xy=[self.mapxy(p) for p in path]
        if len(xy)<2:
            return
        if not dotted:
            d.line(xy,fill=color,width=width,joint="curve")
            return
        offset=0.
        for a,b in zip(xy,xy[1:]):
            length=math.dist(a,b)
            if length==0:
                continue
            cursor=0.
            while cursor<length:
                step=min(length-cursor,(10 if offset<10 else 17)-offset)
                if offset<10:
                    start,stop=cursor/length,(cursor+step)/length
                    d.line([(a[0]+v*(b[0]-a[0]),a[1]+v*(b[1]-a[1])) for v in (start,stop)],fill=color,width=width)
                cursor+=step; offset=(offset+step)%17

    def dot(self,d,xy,r,fill,outline=None,width=1):
        x,y=self.mapxy(xy); d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)
        return x,y

    def stats(self,d,t,frame):
        d.rounded_rectangle((950,22,1572,110),radius=13,fill=SURFACE,outline=LINE,width=2)
        text(d,(975,35),"红方控制度",15,RED,bold=True)
        text(d,(975,58),f"{frame['control'][0]/1000:05.1f}",31,WHITE,bold=True)
        text(d,(1547,35),"蓝方控制度",15,BLUE,bold=True,anchor="rt")
        text(d,(1547,58),f"{frame['control'][1]/1000:05.1f}",31,WHITE,bold=True,anchor="rt")
        text(d,(1260,35),clock(t),38,WHITE,bold=True,anchor="mt")
        text(d,(1260,83),f"剩余 {clock(END-t)}",14,MUTED,anchor="mt")

    def point_marks(self,d,chosen,frame):
        labels={OWN_SUPPLY:(-8,16,"rt"),"guard":(-8,16,"rt"),"out_r":(8,-23,"lt"),
                "wing_rn":(-5,-26,"rt"),"wing_rs":(-6,15,"rt"),"mid_n":(-5,-24,"rt"),
                "mid_s":(-3,15,"rt"),"rune":(-7,15,"rt"),"wing_bs":(10,14,"lt"),
                "out_b":(8,-25,"lt"),"ridge":(10,16,"lt"),"guard_b":(10,-20,"lt")}
        areas={"out_r":0,"out_b":1,"guard":2,"guard_b":3}
        for k,p in POINTS.items():
            color=RED if p.xy[0]<11 else BLUE if p.xy[0]>16 else MUTED
            if k in areas:
                side=frame["owners"][areas[k]]
                color=RED if side==0 else BLUE
                self.dot(d,p.xy,15,None,color,2)
            if k==chosen:
                color=MINT
                self.dot(d,p.xy,21,None,color,3)
            x,y=self.dot(d,p.xy,5,"#0B1D2C",color,2)
            dx,dy,a=labels[k]
            text(d,(x+dx,y+dy),p.label,16 if k==chosen else 13,color,bold=k==chosen,anchor=a,stroke=2)

    def draw(self,t,*,pair=False):
        play=self.replay; n=min(len(play["frames"])-1,int(t//TICK)); f=play["frames"][n]
        decision=play["decisions"][f["decision"]]
        img=self.still.copy(); d=ImageDraw.Draw(img)
        self.stats(d,t,f)
        active=f["target"] if f["target"]!=HOLD else decision["choice"]
        if f["leg"] or pair:
            if pair or t-decision["t"]<8000:
                for row in decision["options"][1:3]:
                    self.path(d,row["path"],"#84A2C3",2,True)
            leg=next((e for e in reversed(play["events"]) if e["kind"]=="dispatch" and e["t"]<=t),None)
            if leg:
                self.path(d,leg["path"],"#0A222C",8)
                self.path(d,leg["path"],MINT,4)
        path=self.ego[max(0,n-26):n+1]
        self.path(d,[*path,sample(self.ego,t)],"#D4FFF1",3)
        if decision["radar"] and 0<=t-decision["t"]<12000:
            self.dot(d,decision["radar"],25,None,AMBER,2)
            x,y=self.mapxy(decision["radar"])
            text(d,(x,y-45),self.contact_label,15,AMBER,bold=True,anchor="mt",stroke=2)
        self.point_marks(d,active,f)
        for side in play["actors"]:
            color=RED if side["team"]==0 else BLUE
            x,y=self.dot(d,sample(side["xy"],t),7,color,"#0B1826",2)
            text(d,(x+10,y+2),side["name"],12,color,stroke=2)
        xy=sample(self.ego,t)
        self.dot(d,xy,19,None,"#CAFFF4",2)
        x,y=self.dot(d,xy,11,MINT,"#142D3A",3)
        text(d,(x+18,y-28),"红哨",18,MINT,bold=True,stroke=3)
        if f["runes"][0] in ("active","activating"):
            a,b=self.mapxy(POINTS["rune"].xy)
            text(d,(a-8,b-32),"大符生效" if f["runes"][0]=="active" else "大符激活中",15,AMBER,bold=True,anchor="rt",stroke=2)
        self.strip(d,t)
        if pair:
            self.pair(d,f)
        elif t>=END:
            self.final(d,f)
        else:
            self.details(d,t,f,decision)
        return img

    def strip(self,d,t):
        y,x0,x1=806,41,1555
        d.line((x0,y,x1,y),fill=LINE,width=4)
        d.line((x0,y,x0+(x1-x0)*t/END,y),fill=MINT,width=4)
        for ms,description in self.timeline:
            x=x0+(x1-x0)*ms/END
            color=MINT if ms<=t else MUTED
            d.ellipse((x-4,y-4,x+4,y+4),fill=color)
            anchor="lt" if ms==0 else "rt" if ms==END else "mt"
            text(d,(x,y+14),description,15,color,bold=True,anchor=anchor)
        mark=x0+(x1-x0)*t/END
        d.ellipse((mark-6,y-6,mark+6,y+6),fill=WHITE)

    def details(self,d,t,f,decision):
        x=1130
        text(d,(x,Y+18),f"态势更新   /   {clock(decision['t'])}",15,FAINT,bold=True)
        text(d,(x,Y+48),decision["label"],31,WHITE,bold=True)
        lines(d,(x,Y+91),decision["body"],409,17,MUTED)
        selected=decision["choice"]
        note="在途" if f["leg"] else "到点" if f["site"] and selected!=HOLD else "保持"
        text(d,(x,Y+163),f"{note}  /  {self.site_label(selected)}",24,MINT,bold=True)
        hp=f["public_hp"]
        text(d,(x,Y+208),"裁判 HP",16,MUTED)
        text(d,(1550,Y+203),f"{hp} / 410" if hp is not None else "未知 · 旧包过期",20,WHITE if hp else AMBER,bold=True,anchor="rt")
        d.rounded_rectangle((x,Y+236,1550,Y+246),5,fill=LINE)
        if hp is not None and hp:
            d.rounded_rectangle((x,Y+236,x+(1550-x)*hp/410,Y+246),5,fill=RED if hp<=123 else MINT)
        for fraction in (.30,.70):
            u=x+(1550-x)*fraction
            d.line((u,Y+232,u,Y+250),fill=WHITE,width=2)
        text(d,(x,Y+261),"30% 进回补  /  70% 放行",15,FAINT)
        text(d,(x,Y+310),"此次排序 · BT 放行后",18,WHITE,bold=True)
        text(d,(1550,Y+313),f"{len(decision['options'])} 个路线候选",14,FAINT,anchor="rt")
        if not decision["options"]:
            text(d,(x,Y+355),"无新任务派发",23,AMBER,bold=True)
        for i,r in enumerate(decision["options"][:4]):
            y=Y+348+i*30
            color=MINT if r["key"]==selected else MUTED
            text(d,(x,y),f"0{i+1}  {self.site_label(r['key'])}",17,color,bold=r["key"]==selected)
            text(d,(1550,y),f"{r['eta']:.1f} s",17,color,anchor="rt")
        text(d,(x,Y+497),"模拟裁判 · 建筑状态",17,WHITE,bold=True)
        for i,color in enumerate((RED,BLUE)):
            xx=x+215*i
            text(d,(xx,Y+530),f"{'红' if i==0 else '蓝'}基地  {f['base'][i]:,}",17,color,bold=True)
            text(d,(xx,Y+561),f"{'红' if i==0 else '蓝'}前哨  {f['outpost'][i]:,}",17,color)

    def final(self,d,f):
        x=1130; result=self.replay["outcome"]
        text(d,(x,Y+20),"07:00  /  模拟裁判结算",19,MUTED,bold=True)
        name="红方胜" if result["winner"]==0 else "蓝方胜" if result["winner"]==1 else "平 / 待结算"
        text(d,(x,Y+61),name,43,RED if result["winner"]==0 else BLUE,bold=True)
        visited=len({e["target"] for e in self.replay["events"] if e["kind"]=="arrive"})
        dispatch=len([e for e in self.replay["events"] if e["kind"]=="dispatch"])
        text(d,(x,Y+167),f"{visited} 个到达点  ·  {dispatch} 次派发",25,MINT,bold=True)
        text(d,(x,Y+228),f"红方 {f['control'][0]/1000:.2f}  /  蓝方 {f['control'][1]/1000:.2f}",21,WHITE)
        text(d,(x,Y+314),"同局行为",19,WHITE,bold=True)
        lines(d,(x,Y+357),"跨半场前压；新鲜态势触发改点；基地告警触发回防；低血回补后复出；裁判断流暂停。",403,20,MUTED)
        lines(d,(x,Y+505),"这一局用于核对行为是否发生。结算来自规则账本，不能用一个编排局推断比赛胜率。",403,19,FAINT)

    def pair(self,d,f):
        x=1130; v=self.alternate["frames"][132_000//TICK]
        text(d,(x,Y+20),"02:12  /  同一前缀的输入对照",19,AMBER,bold=True)
        text(d,(x,Y+67),"一次告警改变去向",33,WHITE,bold=True)
        text(d,(x,Y+170),"收到己方基地告警",19,MUTED)
        text(d,(x,Y+218),"从蓝侧回防 → 红基地守点",26,MINT,bold=True)
        text(d,(x,Y+317),"同一时刻、仅移除告警报文",19,MUTED)
        text(d,(x,Y+365),f"继续当前任务 → {label(v['target'])}",26,AMBER,bold=True)
        comparison=[]
        for branch in (self.replay,self.alternate):
            red,blue=branch["frames"][-1]["control"]
            comparison.append(f"{red/1000:.1f} : {blue/1000:.1f}")
        text(d,(x,Y+502),"终局控制度 · 红 : 蓝",18,WHITE,bold=True)
        text(d,(x,Y+535),f"有告警 {comparison[0]}  /  无告警 {comparison[1]}",18,MUTED)


def make_video(canvas,path,*,slow_before_ms=0,highlights=()):
    command=["ffmpeg","-hide_banner","-loglevel","error","-n","-f","rawvideo","-pixel_format","rgb24",
        "-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","pipe:0","-an","-c:v","libx264",
        "-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        def hold(img, seconds):
            raw=img.tobytes()
            for _ in range(round(seconds*FPS)):
                proc.stdin.write(raw)
        hold(canvas.draw(0),1.2)
        previous=-1
        pauses=iter(sorted(set(highlights)))
        pause=next(pauses,None)
        for chapter,(start,end) in enumerate(zip((0,37_000,76_000,104_000,132_000,178_000,232_000,254_000,300_000,316_000,379_000),
                 (37_000,76_000,104_000,132_000,178_000,232_000,254_000,300_000,316_000,379_000,END),strict=True)):
            step=380 if chapter in (3,4,7,8) else 500
            if start<slow_before_ms: step=min(step,250)
            for t in range(start,end,step):
                assert t>previous
                previous=t
                while pause is not None and pause<=t:
                    hold(canvas.draw(pause),.8)
                    pause=next(pauses,None)
                proc.stdin.write(canvas.draw(t).tobytes())
            if chapter in (3,4,7,8):
                print(f"Encoded through match {clock(end)}",flush=True)
        hold(canvas.draw(END),4.0)
        hold(canvas.draw(132_000,pair=True),5.0)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("FFmpeg did not finish encoding the replay")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",type=Path,default=DEFAULT_MAP)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--preview",type=Path)
    p.add_argument("--preview-only",action="store_true")
    args=p.parse_args()
    for x in (args.out,args.trace,args.preview):
        if x is not None and x.exists():
            raise FileExistsError(x)
    field,sources=load_bundle(args.map.resolve(),"uc")
    grid=Grid(field)
    replay=movie_replay(grid)
    alternate=movie_replay(grid,omit_home_alert=True)
    main=next(x for x in replay["decisions"] if x["t"]==132_000)
    for a,b in zip(replay["frames"],alternate["frames"],strict=True):
        if a["t"]>=132_000:
            break
        assert a==b, "Pair must share the prefix before the alert"
    motion=[e["target"] for e in replay["events"] if e["kind"]=="arrive"]
    if not {"out_b","wing_bs","guard","ridge",OWN_SUPPLY,"mid_n"}.issubset(motion) or main["choice"]!="guard" or alternate["frames"][132000//TICK]["target"]=="guard":
        raise ValueError(f"The fixture did not produce the expected scenario coverage: {motion}")
    outcome=dict(schema="uc_full_map_decision_demo_v1",simulation_only=True,duration_ms=END,decision_proxy_m=CLEARANCE_M,
        motion_model={"cruise_mps":SPEED,"approach_mps":DOCK_SPEED,"mppi_validated":False},map=asdict(field.identity),sources=sources,
        points={k:asdict(v) for k,v in POINTS.items()},replay=replay,alternate_alert_omitted=alternate)
    args.trace.parent.mkdir(parents=True,exist_ok=True)
    with args.trace.open("x",encoding="utf-8") as f:
        json.dump(outcome,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    canvas=Canvas(field,replay,alternate)
    if args.preview:
        args.preview.parent.mkdir(parents=True,exist_ok=True)
        canvas.draw(135_000).save(args.preview)
    if not args.preview_only:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        make_video(canvas,args.out)
        print(args.out)


if __name__=="__main__":
    main()
