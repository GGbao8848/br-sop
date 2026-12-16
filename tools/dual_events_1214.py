"""Offline two-view candidate association on the 12/14 challenge recording.
No tip coordinates are used for the two-box decision. Reports are not PASS signals.
"""
from local_1214 import load_local
import argparse
import json
import cv2 as cv
import numpy as np
from paired_frames_1214 import CAL, OUT, SIDE, TOP, rows, save_csv
from locate_studs import Locator, project

# Nominal 1080p side shaft bases and exclusion locations read on the clear B_side
# calibration picture. Correspondence follows the B_top array, not encounter order.
BASE_B = load_local("BASE_B")
EXCL_B = load_local("EXCL_B")
EXCL_BASE_B = load_local("EXCL_BASE_B")
LABELS=[f"P{i:02}" for i in range(1,12)]+[f"N{i:02}" for i in range(1,20)]

class SideLocator:
    def __init__(self):
        cfg=json.loads((CAL/"studs.json").read_text())
        corners=np.float32(cfg['B_side']['tip_centers_4k'])/2
        self.shafts=np.float32([np.vstack([corners,EXCL_B]), BASE_B+EXCL_BASE_B])
        ref=cv.resize(cv.imread(str(CAL/'B_side.jpg'),0),(1920,1080),interpolation=cv.INTER_AREA)
        self.mask=np.zeros_like(ref)
        poly=np.int32(load_local("side_poly"))
        cv.fillPoly(self.mask,[poly],255)
        cv.rectangle(self.mask,*load_local("side_window"),0,-1)
        self.sift=cv.SIFT_create(nfeatures=4200,contrastThreshold=.019)
        self.bf=cv.BFMatcher()
        self.k0,self.d0=self.sift.detectAndCompute(ref,self.mask)

    def locate(self,frame):
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        k1,d1=self.sift.detectAndCompute(gray,self.mask)
        if d1 is None or len(d1)<2:return None
        good=[m for m,n in self.bf.knnMatch(self.d0,d1,k=2) if m.distance<.74*n.distance]
        if len(good)<35:return None
        a=np.float32([self.k0[m.queryIdx].pt for m in good])
        b=np.float32([k1[m.trainIdx].pt for m in good])
        H,use=cv.findHomography(a,b,cv.RANSAC,3.)
        if H is None or use.sum()<35 or use.mean()<.45:return None
        valid=use.ravel().astype(bool)
        err=np.median(np.linalg.norm(project(a[valid],H)-b[valid],axis=1))
        if cv.contourArea(cv.convexHull(a[valid])) < 95_000 or err>2:return None
        xy=project(self.shafts,H).reshape(self.shafts.shape)
        if np.max(np.linalg.norm(xy-self.shafts,axis=-1))>60:return None
        return xy,int(use.sum()),float(err)

def box(record):
    boxes=json.loads(record["xyxy_1280x720"])
    return np.float32(boxes[0])*1.5 if boxes else None

def within(anchors,rect,margin,above,below):
    if rect is None:return np.zeros(len(anchors),bool)
    x,y,u,v=rect
    px,py=anchors.T
    return (px>=x-margin)&(px<=u+margin)&(py>=v-above)&(py<=v+below)

def movement(boxes):
    if len(boxes)!=9 or any(b is None for b in boxes):
        return float("inf")
    a=np.array(boxes)
    centers=np.column_stack(((a[:,0]+a[:,2])/2,a[:,3]))
    return float(np.linalg.norm(centers[-3:].mean(0)-centers[:3].mean(0)))

def associate(side,top,sboxes,tboxes):
    """Points must be near the working end of both boxes in the same time window."""
    s=np.mean(side,axis=0)
    vote=[]
    for sb,tb in zip(sboxes,tboxes):
        a=within(s,sb,12,42,20)
        b=within(top,tb,15,45,32)
        vote.append(a&b)
    support=np.sum(vote,axis=0)
    if max(movement(sboxes),movement(tboxes))>12:
        return "unknown",[],support
    hits=np.where(support>=np.ceil(.7*len(vote)))[0]
    if len(hits)==0:return "unknown",[],support
    if all(i>=11 for i in hits):return "other",hits.tolist(),support
    if len(hits)>1:return "unknown",hits.tolist(),support
    return LABELS[hits[0]],hits.tolist(),support

def tip_distance(pt,segments):
    a,b=segments
    v=b-a
    t=np.clip(((pt-a)*v).sum(1)/np.maximum((v*v).sum(1),1),0,1)
    return np.linalg.norm(pt-a-v*t[:,None],axis=1)

def process(normal=False):
    cv.setNumThreads(3)
    side=SideLocator()
    top=Locator(CAL)
    prefix="normal_" if normal else ""
    vs,vt=("V15","V17") if normal else ("V14","V16")
    sr=rows(OUT/"V15_scan.csv" if normal else SIDE/'V14_frames.csv')
    tr=rows(OUT/"V17_scan.csv" if normal else TOP/'V16_frames.csv')
    tipsfile=SIDE/'tip_events_v3.csv'
    tips={int(r['frame']):r for r in rows(tipsfile) if r['video']==vs} if tipsfile.exists() else {}
    result=[]
    records=[]
    for pair in rows(OUT/(prefix+'pairs.csv')):
        i,j=int(pair['side']),int(pair['top'])
        a=side.locate(cv.imread(str(OUT/f"{vs}_{i:04}.png")))
        b=top.locate(cv.imread(str(OUT/f"{vt}_{j:04}.png")))
        r=tips.get(i,dict(x="",y=""))
        sb=[box(sr[k]) for k in range(i-4,i+5)]
        tb=[box(tr[k]) for k in range(j-4,j+5)]
        record=dict(**pair,geometry="unknown",joint="",votes=0,tip_x=r['x'],tip_y=r['y'],
                    nearest="",distance="",tip_check="unknown" if tips else "not_run",
                    side_move=round(movement(sb),2),top_move=round(movement(tb),2),
                    side_inliers="",top_inliers="")
        if a is not None and b and b['template']=="B_top" and float(pair["correlation"])>=.45 and sb[4] is not None and tb[4] is not None:
            segments=a[0]
            points=np.array(b['points']+b['exclude'])
            result_id,hits,votes=associate(segments,points,sb,tb)
            record.update(geometry=result_id,joint="|".join(LABELS[k] for k in hits),
                          votes=int(votes.max()),side_inliers=a[1],top_inliers=b["inliers"])
            if r['x']:
                tip=np.array([float(r["x"]),float(r["y"])])
                ds=tip_distance(tip,segments)
                nearest=int(ds.argmin())
                record.update(nearest=LABELS[nearest],distance=round(float(ds[nearest]),1))
                close=[k for k in hits if ds[k]<=12]
                if close and all(k>=11 for k in close):record["tip_check"]="other"
                if len(close)==1 and close[0]<11:record["tip_check"]=LABELS[close[0]]
            records.append(dict(side=i,side_xy=segments.tolist(),top_xy=points.tolist(),
                                side_box=sb[4].tolist(),top_box=tb[4].tolist(),votes=votes.tolist()))
        result.append(record)
        print(i,record["geometry"],record["joint"],record["nearest"],record["distance"],record["tip_check"],flush=True)
    save_csv(OUT/(prefix+"events.csv"),result)
    (OUT/(prefix+"registration.json")).write_text(json.dumps(records))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--normal",action="store_true")
    process(parser.parse_args().normal)
