"""Paired event-window replay. Reuse recorded triggers and synchronization only.

Run from repo root with the previous live_sop.py exported as baseline_live.py
beside this script or on PYTHONPATH. Keep per-event output under runs/.
"""
import argparse
import csv
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2 as cv
import numpy as np

import live_sop as new
from field_review import Model, VIEWS
from field_vision import redness


class Recording:
    def __init__(self, folder, view):
        with (folder / (view+"_clock.csv")).open(encoding="utf-8-sig") as f:
            self.rows=list(csv.DictReader(f))
        self.cap=cv.VideoCapture(str(folder/(view+".mp4")),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
        if not self.cap.isOpened() or int(self.cap.get(7))!=len(self.rows):
            raise ValueError(f"Clock/video mismatch: {folder.name} {view}")

    def around(self, index, arrival, radius):
        if abs(float(self.rows[index]["ms"])-arrival)>1:
            raise ValueError("Event index does not match recorded arrival")
        start=max(0,index-radius)
        if not self.cap.set(cv.CAP_PROP_POS_FRAMES,start):
            raise ValueError("Seek failed")
        origin=float(self.rows[index]["source_ms"])
        result=[]
        for i in range(start,min(len(self.rows),index+radius+1)):
            ok,img=self.cap.read()
            if not ok or img.shape[:2]!=(1080,1920):
                raise ValueError(f"Missing 1080p frame {i}")
            pts=float(self.rows[i]["source_ms"])
            result.append(((pts-origin)/1000,pts,img,float(self.rows[i]["ms"])/1000,i))
        return result


class Cached:
    def __init__(self, model):
        self.model=model
        self.loc=model.loc
        self.cache={}

    def predict(self, image):
        if id(image) not in self.cache:
            self.cache[id(image)]=self.model.predict(image)
        return self.cache[id(image)]


def compare(folder, models, old):
    summary=json.loads((folder/"piece-0001"/"summary.json").read_text(encoding="utf8"))
    streams={v:Recording(folder,v) for v in VIEWS}
    checked={k:set() for k in ("old","new","archive_plus")}
    changes=[]
    models["side"].loc.prior=models["side"].loc.keyframe=None
    try:
        for original in summary["events"]:
            buf={v:streams[v].around(original[v],original[v+"_ms"],21 if v=="side" else 5) for v in VIEWS}
            cached={v:Cached(models[v]) for v in VIEWS}
            # The live hint is not logged. Reconstruct supplemental strong frames
            # using the same archived box for both versions.
            strong=set()
            if "siderect" in original:
                x,y,w,h=original["siderect"]
                strong={row[0] for row in buf["side"] if abs(row[0])<.29 and
                        redness(row[2],(x,y,x+w,y+h))>=10}
            regs={}
            def registration(loc,v,image):
                if v not in regs:
                    regs[v]=real_register(loc,v,image)
                return regs[v]
            real_register=new.register
            item={k:original[k] for k in ("time","side","top","state","joint","votes","reason")}
            for name,module in (("old",old),("new",new)):
                event=dict(state="unknown",geometry="unknown",joint="",votes=0,
                           offset_ms=original["offset_ms"])
                with patch.object(module,"register",registration):
                    module.evaluate_event(cached,event,dict.fromkeys(VIEWS,0.),buf,strong)
                if event["reason"].startswith("判定异常"):
                    raise RuntimeError(event["reason"])
                if event["state"]=="hit":
                    checked[name].add(event["geometry"])
                item[name]=event
            if original["state"]=="hit":
                checked["archive_plus"].add(original["geometry"])
            elif (original["state"]=="unknown" and original["reason"].startswith("工具灯信号偏弱")
                  and original["votes"]==9 and original["joint"]==item["new"]["geometry"]
                  and item["new"]["state"]=="hit" and "lamp_pulse" in item["new"]):
                checked["archive_plus"].add(original["joint"])
            changes.append(item)
    finally:
        for stream in streams.values():
            stream.cap.release()
    return dict(archive=summary["checked"],**{k:sorted(v) for k,v in checked.items()},events=changes)


def main():
    import baseline_live as old
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    out=Path("runs")/time.strftime("lamp-ab-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out,flush=True)
    models={v:Model(v) for v in VIEWS}
    for folder in args.folders:
        start=time.monotonic()
        result=compare(folder,models,old)
        (out/(folder.name+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
        print(folder.name,len(result["events"]),*[len(result[k]) for k in
              ("archive","old","new","archive_plus")],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
