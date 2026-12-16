"""Find additional light-on examples on V12, V09 and V10 without requiring new user labels."""
import csv
import os
from pathlib import Path
import sys
import cv2 as cv
import openvino as ov
import numpy as np
from side_tip_1214 import RUN, CAL, ROOT
sys.path.insert(0,str(ROOT))
from yolox_rtsp import detect
os.environ.pop('OPENCV_FFMPEG_CAPTURE_OPTIONS',None)

def check(net,source,vid,end):
    cap = cv.VideoCapture(str(source),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,6])
    out = RUN/vid
    out.mkdir(exist_ok=True)
    rows=[]
    for n in range(end):
        if not cap.grab():
            break
        if n%3:
            continue
        ok,raw = cap.retrieve()
        if not ok:
            continue
        img = cv.resize(raw,(1920,1080),interpolation=cv.INTER_AREA)
        boxes,scores,_,_ = detect(net,net.output(0),img,640,.5,.45)
        if not len(boxes):
            continue
        x,y,u,v = np.rint(boxes[0]).astype(int)
        if v-y<100 or u-x>v-y:
            continue
        roi = img[max(0,y+int((v-y)*.38)):min(1080,y+int((v-y)*.82)),max(0,x):u]
        if not roi.size:
            continue
        b,g,r = cv.split(roi)
        red = int(np.sum((r>170)&(g<110)&(b<140)&((r.astype(int)-g)>85)))
        if red<10:
            continue
        cx = (x+u)//2
        left,top = np.clip(cx-125,0,1670),np.clip(v-128,0,864)
        cv.imwrite(str(out/f"{n:04d}.png"),img[top:top+216,left:left+250])
        rows.append(dict(frame=n,red=red,center=cx,bottom=v,left=left,top=top,
                         width=u-x,height=v-y))
    cap.release()
    if rows:
        with (out/'red.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(vid,len(rows),flush=True)

if __name__=='__main__':
    cv.setNumThreads(2)
    net=ov.Core().compile_model(str(ROOT/'tool_side_1214_v1.onnx'),'CPU')
    with (CAL.parent/'videos.csv').open(encoding='utf-8-sig') as f:
        src = {r['video']:Path(sys.argv[1])/r['file'] for r in csv.DictReader(f)}
    for vid,end in (('V12',3775),('V09',2290),('V10',3319)):
        check(net,src[vid],vid,end)
