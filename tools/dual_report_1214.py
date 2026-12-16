"""Build the offline case review from the two real, segmented test recordings."""
import base64
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from paired_frames_1214 import OUT, SIDE, rows
from dual_events_1214 import LABELS

def jpeg(image,quality=94):
    ok,data=cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,quality])
    if not ok:raise RuntimeError("JPEG encode")
    return "data:image/jpeg;base64,"+base64.b64encode(data).decode("ascii")

def panel(img,bb,anchors,ids,side):
    x,y,u,v=bb
    mx=(x+u)/2
    my=v-(125 if side else 48)
    w,h=(520,416) if side else (440,352)
    left=int(np.clip(mx-w/2,0,1920-w))
    top=int(np.clip(my-h/2,0,1080-h))
    crop=img[top:top+h,left:left+w].copy()
    points=[]
    for i,p in enumerate(anchors):
        ax,ay=(p[0]-left,p[1]-top)
        if 0<ax<w and 0<ay<h and (LABELS[i] in ids or (not side and i<11)):
            points.append([LABELS[i],round(ax,1),round(ay,1),LABELS[i] in ids])
    return dict(image=jpeg(crop),w=w,h=h,rect=[x-left,y-top,u-x,v-y],marks=points)

def build():
    sets=[]
    for prefix,vs,vt in [("",'V14','V16'),("normal_","V15","V17")]:
        regs={a['side']:a for a in json.loads((OUT/(prefix+"registration.json")).read_text())}
        seen=set()
        events=[]
        for r in rows(OUT/(prefix+"events.csv")):
            i,j=int(r['side']),int(r['top'])
            name=r['geometry']
            state="other" if name=="other" else "unknown" if name=="unknown" else "repeat" if name in seen else "hit"
            if state=="hit":seen.add(name)
            record=dict(**r,state=state)
            if i in regs:
                a=regs[i]
                ids=r["joint"].split("|")
                for view,key,num in [('side',vs,i),('top',vt,j)]:
                    img=cv.imread(str(OUT/f"{key}_{num:04}.png"))
                    points=np.array(a[view+"_xy"])
                    if view=='side':points=points.mean(axis=0)
                    record[view+'Pic']=panel(img,a[view+'_box'],points,ids,view=='side')
            events.append(record)
        gap=OUT/f"{vs}_transitions.jpg"
        sets.append(dict(vs=vs,vt=vt,target_count=11,events=events,problem=jpeg(cv.imread(str(gap))) if gap.exists() else None))
    html=Path(__file__).with_name("dual_review_1214.html").read_text(encoding="utf8")
    (OUT/"review.html").write_text(html.replace("/*DATA*/",json.dumps(sets,separators=(",",":"))),encoding="utf8")
    print('offline review:',[(s["vs"],len(s["events"])) for s in sets])

if __name__=="__main__":
    build()
