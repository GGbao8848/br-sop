"""Offline detection on local 16:9 videos. Save raw PTS to handle decoder time jumps."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
import openvino as ov
from paired_frames_1214 import BASE, ROOT, OUT, rows
sys.path.insert(0,str(ROOT))
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]=""
from yolox_rtsp import detect

def redness(img,box):
    x,y,u,v=np.rint(box).astype(int)
    if v-y<100 or u-x>v-y:return 0
    roi=img[max(0,y+int((v-y)*.38)):min(1080,y+int((v-y)*.82)),max(0,x):min(1920,u)]
    if not roi.size:return 0
    b,g,r=cv.split(roi)
    return int(np.sum((r>170)&(g<110)&(b<140)&((r.astype(int)-g)>85)))

def scan(src,view,output,device="CPU"):
    side=view=="side"
    core=ov.Core()
    net=core.compile_model(str(ROOT/f"tool_{view}_1214_v1.onnx"),device)
    cap=cv.VideoCapture(str(src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,6])
    if not cap.isOpened():raise OSError(src)
    if cap.get(cv.CAP_PROP_FRAME_WIDTH)*9!=cap.get(cv.CAP_PROP_FRAME_HEIGHT)*16:
        raise ValueError("Expected uncropped 16:9 video")
    n=0
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.with_suffix(".partial").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["frame","pts_ms","red","max_score","xyxy_1280x720"])
        while True:
            ok,img=cap.read()
            if not ok:break
            shrunk=cv.resize(img,(1280,720),interpolation=cv.INTER_LINEAR)
            boxes,scores,_,_=detect(net,net.output(0),shrunk,640,.5 if side else .3,.45)
            boxes=np.rint(boxes).astype(int)
            red=redness(cv.resize(img,(1920,1080),interpolation=cv.INTER_AREA),boxes[0]*1.5) if side and len(boxes) else 0
            w.writerow([n,round(cap.get(cv.CAP_PROP_POS_MSEC),1),red,round(float(max(scores,default=0)),4),json.dumps(boxes.tolist())])
            n+=1
            if n%500==0: print(view,n,flush=True)
    cap.release()
    if not n:raise ValueError(src)
    output.with_suffix(".partial").replace(output)
    print(view,n,"decoded",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--videos",nargs="+",default=["V15","V17"])
    parser.add_argument("--device",default="CPU")
    args=parser.parse_args()
    cv.setNumThreads(3)
    videos={r["video"]:r for r in rows(BASE/"videos.csv")}
    for key in args.videos:
        item=videos[key]
        scan(args.source/item['file'],item["camera"],OUT/(key+"_scan.csv"),args.device)
