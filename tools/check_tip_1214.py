"""Offline sanity check for prototype tip candidates on V14. LED is only used to sample events."""
import csv
import json
from pathlib import Path
import argparse

import cv2 as cv
import numpy as np
from side_tip_1214 import RUN, CAL, templates, locate

def measure(source):
    bank = templates()
    cv.setNumThreads(2)
    with (RUN/"V14_frames.csv").open() as f:
        boxes = list(csv.DictReader(f))
    cap = cv.VideoCapture(str(source),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,6])
    out = RUN/"tip_samples"
    out.mkdir(exist_ok=True)
    records = []
    for n,rec in enumerate(boxes):
        if not cap.grab():
            break
        x,y,u,v = np.rint(np.array(json.loads(rec["xyxy_1280x720"])[0])*1.5).astype(int)
        ok,raw = cap.retrieve()
        if not ok:
            continue
        img = cv.resize(raw,(1920,1080),interpolation=cv.INTER_AREA)
        roi = img[max(0,y+int((v-y)*.38)):min(1080,y+int((v-y)*.82)),max(0,x):u]
        b,g,r = cv.split(roi)
        red = int(np.sum((r>170)&(g<110)&(b<140)&((r.astype(int)-g)>85)))
        cx = (x+u)//2
        left,top = np.clip(cx-125,0,1670),np.clip(v-128,0,864)
        if v-y>=115:
            cv.imwrite(str(out/f"{n:04d}.png"),img[top:top+216,left:left+250])
        tip = locate(cv.cvtColor(img,cv.COLOR_BGR2GRAY),(x,y,u,v),bank)
        records.append(dict(frame=n,red=red,center=cx,bottom=v,left=left,top=top,
                            width=u-x,height=v-y,x='',y='',ncc='',template='') | (tip or {}))
        if n%500==0:
            print(n,flush=True)
    cap.release()
    with (RUN/"tip_track.csv").open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(len(records))

def events(records):
    groups = []
    for i,r in enumerate(records):
        if int(r['red']) < 10:
            continue
        if not groups or i-groups[-1][-1]>7:
            groups.append([])
        groups[-1].append(i)
    return [g for g in groups if len(g)>=3]

def summarize():
    with (RUN/"tip_track.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (CAL/'cases.csv').open(encoding='utf-8-sig') as f:
        tuned = [int(c['side_frame0']) for c in csv.DictReader(f)]
    tiles,results = [],[]
    for g in events(rows):
        near = any(min(g)-15 <= k <= max(g)+15 for k in tuned)
        mid = g[len(g)//2]
        r = rows[mid]
        coords = np.array([[float(rows[k]["x"]),float(rows[k]["y"])] for k in g if rows[k]["x"]])
        pred = None
        if len(coords) >= 3:
            distances = np.linalg.norm(coords[None]-coords[:,None],axis=-1)
            clusters = distances<=6
            mask = clusters[np.argmax(clusters.sum(axis=1))]
            if mask.sum() >= max(3, .5*len(g)):
                pred = np.median(coords[mask],axis=0)
        tile = cv.imread(str(RUN/'tip_samples'/f"{mid:04d}.png"))
        if tile is None:
            tile = np.zeros((216,250,3),np.uint8)
        top = int(r['top'])
        left = int(r['left'])
        if pred is not None:
            pos = tuple(np.rint(pred-[left,top]).astype(int))
            cv.circle(tile,pos,9,(10,255,100),1,cv.LINE_AA)
        info = f"{mid} {'dev' if near else 'check'} {len(coords)}/{len(g)}"
        cv.rectangle(tile,(0,0),(250,24),(24,25,30),-1)
        cv.putText(tile,info,(7,17),cv.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv.LINE_AA)
        tiles.append(tile)
        results.append(dict(frame=mid,first=g[0],last=g[-1],group="dev" if near else "check",
                            bright=len(g),matched=len(coords),x=pred[0] if pred is not None else "",
                            y=pred[1] if pred is not None else "",left=left,top=top))
        print(info,pred)
    with (RUN/"tip_events.csv").open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    while len(tiles)%4:
        tiles.append(np.zeros_like(tiles[0]))
    cv.imwrite(str(RUN/'tip_events.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    args = p.parse_args()
    if args.source:
        measure(args.source)
    summarize()
