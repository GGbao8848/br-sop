"""Local regression for fixed obstructions at known removal windows (25 fps)."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from benchmark_fixture import Fixture
from lamp_demo import TopChange
from top_scene import sample, Scene


def bench(path, empty, removals):
    cap=cv.VideoCapture(str(path/"top.mp4"),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
    if not cap.isOpened() or abs(cap.get(5)-25)>.01:
        raise ValueError("Expected 25 fps top.mp4")

    def frames(start,count):
        if not cap.set(1,round(start*25)):
            raise ValueError("Missing frames")
        for i in range(count):
            if i%3:
                if not cap.grab():raise ValueError("Missing frame")
                continue
            ok,f=cap.read()
            if not ok or f.shape[:2]!=(1080,1920):raise ValueError("Missing 1080p frame")
            yield i/25,f

    def gray(img):
        return cv.cvtColor(cv.cvtColor(img,cv.COLOR_BGR2GRAY),cv.COLOR_GRAY2BGR)

    fixtures=[Fixture("horizontal",(960,470),0,70),Fixture("plate",(1059,508),90,320)]
    cases=[("original",lambda x:x,[]),("gray",gray,[])]
    cases.extend((f.name,f.apply,[f.polygon]) for f in fixtures)
    refs=list(frames(empty,25))
    scenes=[Scene.learn(poly,[sample(fn(img)) for _,img in refs]) for _,fn,poly in cases]
    scores=np.zeros((len(cases),2),int)
    for t in removals:
        pairs=[(TopChange(),TopChange(s)) for s in scenes]
        for pair in pairs:
            for change in pair:change.loading(True); change.loaded()
        for at,img in frames(t-2,175):
            for j,(_,fn,_) in enumerate(cases):
                frame=fn(img)
                for k,change in enumerate(pairs[j]):
                    if change.table("top",at,frame)=="removed":
                        scores[j,k]+=1
    cap.release()
    for (name,_,_),score in zip(cases,scores):
        print(name,"legacy / learned",*score,"of",len(removals))
    if np.any(scores[:,1]!=len(removals)):
        raise RuntimeError("Missed changeover")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording",type=Path)
    ap.add_argument("--empty",type=float,required=True,help="Start of stable empty second")
    ap.add_argument("--removals",type=float,nargs="+",required=True,help="Known empty times in top.mp4 seconds")
    args=ap.parse_args()
    bench(args.recording,args.empty,args.removals)
