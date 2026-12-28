"""Local paired review. Detections are candidates, never a release decision."""
from pathlib import Path
import argparse
import csv
import json
import os
from datetime import datetime
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2 as cv
import numpy as np
from field_vision import (CAL, CFG, COUNT, ROOT, rows, save_csv, SideLocator, associate,
                          LABELS, movement, Locator, TopLocator, panel, jpeg, redness, detect, ov)

HOME=ROOT/"runs"/"field"
VIEWS=("side","top")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]="rtsp_transport;tcp"
cv.setNumThreads(2)

def folder(label):
    path=HOME/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-"+label)
    path.mkdir(parents=True)
    return path

def register(loc,view,img):
    result=loc.locate(img)
    if result is None: return None,0
    if view=="side": return result[:2]
    if result["template"] not in getattr(loc, "allowed_templates", (getattr(loc, "accepted_template", "B_top"),)): return None,0
    return np.float32(result["points"]+result["exclude"]),result["inliers"]

class Model:
    def __init__(self,view,detector=None):
        if not COUNT:raise ValueError("缺少本机标定配置 field_private.json")
        self.view=view
        demo = view == "top" and detector is not None
        self.loc = TopLocator(CAL) if demo else (SideLocator() if view=="side" else Locator(CAL))
        core=ov.Core()
        self.device=os.getenv("BRSOP_DEVICE","CPU").strip().upper()
        if self.device not in core.available_devices and not (
                self.device=="GPU" and any(d.startswith("GPU.") for d in core.available_devices)):
            raise ValueError(f"OpenVINO 找不到 {self.device}，可用设备 {core.available_devices}")
        options={"PERFORMANCE_HINT":"LATENCY"}
        if self.device=="CPU":
            # Leave headroom for camera decode and concurrent SIFT.
            options["INFERENCE_NUM_THREADS"]=6 if demo and (os.cpu_count() or 1)>=12 else 4
        if detector is None:
            # Historical dual-detector modes still use their original exports.
            detector=str(ROOT/f"tool_{view}_1214_v1.onnx")
        self.net=core.compile_model(detector,self.device,options)
        self.request = self.net.create_infer_request() if demo else None

    def predict(self,raw):
        small=cv.resize(raw,(1280,720))
        boxes,scores,_,_=detect(self.net,self.net.output(0),small,640,.5 if self.view=="side" else .3,.45,request=self.request)
        boxes=np.rint(boxes).astype(int)
        red=0
        if len(boxes) and self.view=="side":
            red=redness(resize(raw),boxes[0]*1.5)
        return boxes,red,round(float(max(scores,default=0)),4)

def resize(img):
    return cv.resize(img,(1920,1080),interpolation=cv.INTER_AREA) if img.shape[:2]!=(1080,1920) else img

def scan(video,out,model,notify=print):
    view=model.view
    cap=cv.VideoCapture(str(video),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,3])
    if not cap.isOpened(): raise ValueError("无法打开 "+view+" 录像")
    try:
        fps=cap.get(cv.CAP_PROP_FPS)
        if not 24<=fps<=26: raise ValueError(f"{view} 帧率 {fps:.2f}，请用 25 fps 原速视频")
        if cap.get(3)*9!=cap.get(4)*16: raise ValueError("画面须为未裁切的 16:9")
        clock=out/(view+"_clock.csv")
        recorded=rows(clock) if clock.exists() else None
        if recorded:
            arrival=np.array([float(r["ms"]) for r in recorded])
            source=np.array([float(r["source_ms"]) for r in recorded])
            # Keep gaps in valid RTSP presentation times, but put the two
            # independent origins on the same local receive-time axis.
            use_pts=(np.isfinite(source).all() and np.all(np.diff(source)>0)
                     and 35 <= np.median(np.diff(source)) <= 45)
            timestamps=source+np.median(arrival-source) if use_pts else arrival
            (out/(view+"_timing.txt")).write_text("stream PTS + median local offset" if use_pts
                                                else "arrival time only",encoding="utf8")
        data=[]
        while True:
            ok,raw=cap.read()
            if not ok: break
            n=len(data)
            boxes,red,score=model.predict(raw)
            ts=round(cap.get(cv.CAP_PROP_POS_MSEC),2)
            if recorded is not None:
                if n>=len(recorded): raise ValueError("录像比时间记录多，需检查")
                ts=round(float(timestamps[n]),3)
            data.append(dict(frame=n,pts_ms=ts,red=red,max_score=score,xyxy_1280x720=json.dumps(boxes.tolist())))
            if n%100==0: notify(f"{view} 已检测 {n} 帧")
        if recorded is not None and len(recorded)!=len(data): raise ValueError("录像解码不完整，检查磁盘和录像")
        if len(data)<50: raise ValueError("录像时间太短，请至少保留几秒完整动作")
        save_csv(out/(view+"_scan.csv"),data)
        return data
    finally: cap.release()

class Track:
    def __init__(self,data):
        self.ts=np.array([float(r["pts_ms"]) for r in data])
        if not np.isfinite(self.ts).all() or np.any(np.diff(self.ts)<=0):
            raise ValueError("时间戳缺失或倒退，无法自动配对，请人工复核")
        self.gaps=np.flatnonzero(np.diff(self.ts)>75)
        self.boxes=[np.float32(json.loads(r["xyxy_1280x720"]))*1.5 for r in data]
        self.light=np.array([int(r['red']) for r in data])
        # Discontinuous motion and ambiguous detections do not contribute to clock alignment.
        a=np.array([b[0] if len(b)==1 else [np.nan]*4 for b in self.boxes])
        self.motion=np.full(len(data),np.nan)
        d=np.minimum(np.linalg.norm(a[4:]-a[:-4],axis=1),195)
        d[self.ts[4:]-self.ts[:-4]>205]=np.nan
        self.motion[2:-2]=d
    def windows(self):
        h=np.where(self.light>=10)[0]
        if len(h)==0:return []
        return [g for g in np.split(h,np.flatnonzero((np.diff(h)>7)|(np.diff(self.ts[h])>295))+1) if len(g)>=3]
    def window(self,i):
        if i<4 or i+4>=len(self.ts):return None
        if max(np.diff(self.ts[i-4:i+5]))>75:return None
        win=self.boxes[i-4:i+5]
        if any(len(b)!=1 for b in win):return None
        return [b[0] for b in win]

def nearest(times,x):
    j=np.clip(np.searchsorted(times,x),1,len(times)-1)
    return np.where(x-times[j-1]<=times[j]-x,j-1,j)

def sync(s,t,i,live=False):
    # Search on the timestamp axis so dropped video frames do not shift later pairs.
    center=s.ts[i]
    ix=np.flatnonzero((np.abs(s.ts-center)<=6600)&np.isfinite(s.motion))
    if len(ix)<45: return None
    lag=np.arange(-600,601,20) if live else np.arange(-4000,4001,20)
    x=s.ts[ix,None]+lag
    j=nearest(t.ts,x)
    a,b=np.broadcast_to(s.motion[ix,None],x.shape),t.motion[j]
    valid=(np.abs(t.ts[j]-x)<=24)&np.isfinite(b)
    n=valid.sum(0)
    def norm(v):
        v=np.where(valid,v,0.)
        return np.where(valid,v-v.sum(0)/n.clip(min=1),0)
    a,b=norm(a),norm(b)
    den=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    cc=np.where((n>=max(45,len(ix)*.42))&(den>n*5),(a*b).sum(0)/den.clip(min=.01),-1)
    k=int(np.argmax(cc))
    alt=cc[np.abs(lag-lag[k])>=240].max(initial=-1)
    if cc[k]<.45 or cc[k]-alt<.055 or k in (0,len(cc)-1): return None
    target=center+lag[k]
    right=int(nearest(t.ts,target))
    if abs(t.ts[right]-target)>24:return None
    return right,float(round(cc[k],3)),int(lag[k])

class Evidence:
    """Read exactly the same decode order as detection, without seeking by FPS."""
    def __init__(self,files):
        self.files=files
        self.caps={}
        self.next={v:0 for v in VIEWS}

    def __call__(self,view,indices):
        if not indices:return {}
        if view not in self.caps or min(indices)<self.next[view]:
            if view in self.caps:self.caps[view].release()
            self.caps[view]=cv.VideoCapture(str(self.files[view]),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,3])
            self.next[view]=0
        cap=self.caps[view]
        found={}
        for i in range(self.next[view],max(indices)+1):
            if not cap.grab():break
            self.next[view]=i+1
            if i in indices:
                ok,frame=cap.retrieve()
                if ok:found[i]=resize(frame)
        return found

    def close(self):
        for cap in self.caps.values():cap.release()

def evaluate(s,t,models,get_images,out,live=False,notify=print):
    events=[]
    for group in s.windows():
        i=int(group[len(group)//2])
        match=sync(s,t,i,live)
        j,cc,offset=match or (None,0,None)
        events.append(dict(side=i,top=j,side_ms=round(float(s.ts[i])),top_ms=None if j is None else round(float(t.ts[j])),
            correlation=cc,offset_ms=offset,geometry="unknown",joint="",votes=0,state="unknown",reason=""))
    seen=set()
    gaps=[]
    for view,track in zip(VIEWS,[s,t]):
        for idx in track.gaps:
            gaps.append([view,round(float(track.ts[idx])),round(float(track.ts[idx+1]))])
    for start in range(0,len(events),8):
        batch=events[start:start+8]
        frames={v:get_images(v,{r[v] for r in batch if r[v] is not None}) for v in VIEWS}
        for num,r in enumerate(batch,start+1):
            notify(f"复核亮灯候选 {num} / {len(events)}")
            i,j=r['side'],r['top']
            a,b=frames["side"].get(i),frames["top"].get(j)
            if j is None:r["reason"]="双路对时无可靠峰值或时间不在另一视角内"
            elif a is None or b is None:r["reason"]="缺少配对图像"
            elif s.window(i) is None or t.window(j) is None:
                r["reason"]="九帧内有断帧、缺框、多框或超出录像边界"
            else:
                xs,xt=s.window(i),t.window(j)
                side,ns=register(models["side"].loc,"side",a)
                top,nt=register(models["top"].loc,"top",b)
                if side is None or top is None:r["reason"]="反向件配准失败或方向不符"
                else:
                    key,hits,votes=associate(side,top,xs,xt)
                    reason="双视角落点不唯一或支持不足"
                    if max(movement(xs),movement(xt))>12: reason="工具移动中，未满足停稳条件"
                    state="other" if key=="other" else "unknown" if key=="unknown" else "repeat" if key in seen else "hit"
                    if state=="hit":seen.add(key)
                    ids=[LABELS[h] for h in hits]
                    r.update(geometry=key,joint="|".join(ids),votes=int(max(votes)),state=state,
                             reason=reason if state=="unknown" else "",side_inliers=ns,top_inliers=nt)
                    r["sidePic"]=panel(a,xs[4],side.mean(0),ids,True)
                    r["topPic"]=panel(b,xt[4],top,ids,False)
            for view,img in (("side",a),("top",b)):
                if img is not None and view+"Pic" not in r:
                    r[view+"Pic"]=dict(image=jpeg(cv.resize(img,(800,450))),w=800,h=450,marks=[])
    return dict(vs="本轮",vt="",events=events,gaps=gaps,target_count=COUNT,missing=sorted(set(LABELS[:COUNT])-seen),
                source="相机录制" if live else "双路录像",run=out.name)

def report(result,out):
    plain=[{k:v for k,v in e.items() if not k.endswith('Pic')} for e in result['events']]
    (out/"summary.json").write_text(json.dumps(dict(result,events=plain),ensure_ascii=False,indent=2),encoding="utf8")
    keys=["side","top","side_ms","top_ms","correlation","offset_ms","geometry","joint","votes","state","reason","side_inliers","top_inliers"]
    with (out/"events.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=keys)
        w.writeheader()
        w.writerows(plain)
    html=Path(__file__).with_name("dual_review_1214.html").read_text(encoding="utf8")
    (out/"review.html").write_text(html.replace("/*DATA*/",json.dumps([result],ensure_ascii=False).replace("<","\\u003c")),encoding="utf8")

def run(files,out,models=None,live=False,notify=print):
    if files['side'].samefile(files['top']):raise ValueError("两路不能用同一个文件")
    models=models or {v:Model(v) for v in VIEWS}
    tracks=[Track(scan(files[v],out,models[v],notify)) for v in VIEWS]
    notify("根据工具运动估算两路相对时间")
    reader=Evidence(files)
    try:
        # A fresh capture may have moved since preview. Bootstrap from its
        # own first frame, before a hand can cover the workpiece.
        anchor=models["side"].loc
        anchor.prior=anchor.keyframe=None
        first=reader("side",{0}).get(0)
        if first is not None:anchor.locate(first)
        data=evaluate(*tracks,models,reader,out,live,notify)
    finally:reader.close()
    if (out/"incomplete.txt").exists():data["incomplete"]=True
    report(data,out)
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("side",type=Path)
    p.add_argument("top",type=Path)
    a=p.parse_args()
    out=folder("files")
    print(out,flush=True)
    run(vars(a),out,notify=lambda s:print(s,flush=True))
