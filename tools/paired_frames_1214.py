"""Cache 1080p views from V14 and V16. Times are approximate, never treat them as a shared clock."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/sop_1214"
CAL = BASE / "calibration"
OUT = ROOT / "runs/dual1214_v1"
SIDE = ROOT / "runs/side1214_v1"
TOP = ROOT / "runs/top1214_v1"

def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save_csv(file, data):
    with file.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def motion(file):
    boxes = [json.loads(r["xyxy_1280x720"]) for r in rows(file)]
    v=np.array([b[0] if b else [np.nan]*4 for b in boxes],float)
    return np.nan_to_num(np.minimum(np.linalg.norm(v[4:]-v[:-4],axis=-1),130))

def offsets():
    s=motion(SIDE/"V14_frames.csv")
    t=motion(TOP/"V16_frames.csv")
    result=[]
    for start,end in [(80,380),(380,1100),(1100,1750),(1750,2230)]:
        strength,j=max((float(np.corrcoef(s[start:end],t[start+j:end+j])[0,1]),j)
                       for j in range(-70,60))
        result.append((start,end,j,round(strength,3)))
    return result

def extract(source,normal=False):
    OUT.mkdir(exist_ok=True)
    cv.setNumThreads(3)
    videos={r["video"]:source/r["file"] for r in rows(BASE/"videos.csv")}
    pairs=[]
    if normal:
        from check_tip_1214 import events
        data=rows(OUT/'V15_scan.csv')
        sequence=[g[len(g)//2] for g in events(data)]
        s,t=motion(OUT/'V15_scan.csv'),motion(OUT/'V17_scan.csv')
        intervals=[]
        for start,end in ((100,400),(450,900),(900,1325)):
            cc,delta=max((float(np.corrcoef(s[start:end],t[start+j:end+j])[0,1]),j)
                         for j in range(-98,95))
            intervals.append((start,end,delta,round(cc,3)))
        vids=['V15','V17']
    else:
        from check_tip_1214 import events
        sequence=[g[len(g)//2] for g in events(rows(SIDE/"tip_track.csv"))]
        intervals=offsets()
        vids=['V14','V16']
    print("Motion time offsets",intervals,flush=True)
    for n in sequence:
        _,_,delta,cc=next(p for p in intervals if p[0]<=n<p[1])
        pairs.append(dict(side=n,top=n+delta,delta=delta,correlation=cc))
    for v,col in zip(vids,["side","top"]):
        cap=cv.VideoCapture(str(videos[v]),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,6])
        marks={p[col]:p for p in pairs}
        for i in range(max(marks)+1):
            if not cap.grab():
                raise RuntimeError((v,i))
            if i not in marks:continue
            ok,frame=cap.retrieve()
            if not ok:raise RuntimeError((v,i))
            marks[i][col+"_ms"]=round(cap.get(cv.CAP_PROP_POS_MSEC),1)
            m=cv.resize(frame,(1920,1080),interpolation=cv.INTER_AREA)
            assert cv.imwrite(str(OUT/f"{v}_{i:04}.png"),m)
        cap.release()
        print(v,len(marks),flush=True)
    save_csv(OUT/("normal_pairs.csv" if normal else "pairs.csv"),pairs)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--normal",action="store_true")
    args=p.parse_args()
    extract(args.source,args.normal)
