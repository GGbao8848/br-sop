"""Generic geometry and inspection helpers. All station geometry stays outside Git."""
import base64
import csv
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
import openvino as ov

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from yolox_rtsp import detect
CAL=ROOT/"datasets"/"sop_1214"/"calibration"
PROFILE=CAL/"field_private.json"
CFG=json.loads(PROFILE.read_text(encoding="utf8")) if PROFILE.exists() else {}
MASKS=CFG.get("masks",{})
COUNT=len(CFG.get("targets_base",[]))
LABELS=[f"P{i+1:02}" for i in range(COUNT)]+[f"N{i+1:02}" for i in range(len(CFG.get("other",[])))]

def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save_csv(file, data):
    with file.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def redness(img,box):
    x,y,u,v=np.rint(box).astype(int)
    if v-y<100 or u-x>v-y:return 0
    roi=img[max(0,y+int((v-y)*.38)):min(1080,y+int((v-y)*.82)),max(0,x):min(1920,u)]
    if not roi.size:return 0
    b,g,r=cv.split(roi)
    return int(np.sum((r>170)&(g<110)&(b<140)&((r.astype(int)-g)>85)))

def project(points, matrix):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix)[:, 0]


def gray(frame):
    if frame is None or frame.shape[1] * 9 != frame.shape[0] * 16:
        raise ValueError("Expected an uncropped 16:9 frame")
    return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (1440, 810), interpolation=cv.INTER_AREA)


class Locator:
    def __init__(self, folder, config=None):
        self.sift = cv.SIFT_create(nfeatures=3200, contrastThreshold=0.024)
        self.bf = cv.BFMatcher()
        self.refs = {}
        cfg = json.loads((config or folder / "studs.json").read_text(encoding="utf-8"))
        for name, poly in MASKS.items():
            ref = gray(cv.imread(str(folder / (name + ".jpg"))))
            mask = cv.fillPoly(np.zeros_like(ref), [np.int32(np.array(poly) * 1.5)], 255)
            key, desc = self.sift.detectAndCompute(ref, mask)
            self.refs[name] = (cfg[name], key, desc)

    def locate(self, frame):
        image = gray(frame)
        key, desc = self.sift.detectAndCompute(image, None)
        options = []
        if desc is None or len(desc) < 2:
            return None
        for name, (config, ref_key, ref_desc) in self.refs.items():
            matches = [m for m, n in self.bf.knnMatch(ref_desc, desc, k=2)
                       if m.distance < 0.72 * n.distance]
            if len(matches) < 24:
                continue
            a = np.float32([ref_key[m.queryIdx].pt for m in matches])
            b = np.float32([key[m.trainIdx].pt for m in matches])
            H, inliers = cv.findHomography(a, b, cv.RANSAC, 3.5)
            if H is None or inliers.sum() < 24 or inliers.mean() < 0.45:
                continue
            use = inliers.ravel().astype(bool)
            err = np.linalg.norm(project(a[use], H) - b[use], axis=1)
            coverage = cv.contourArea(cv.convexHull(a[use])) / image.size
            # Reject the other template matching through a 180 degree rotation.
            p, q, r = project([[720, 405], [820, 405], [720, 505]], H)
            if not (55 < (q-p)[0] < 140 and 55 < (r-p)[1] < 140
                    and abs((q-p)[1]) < 42 and abs((r-p)[0]) < 42
                    and coverage > 0.10 and np.median(err) < 2):
                continue
            def mapped(field):
                raw = np.float32(config[field]) * (1440 / 3840)
                return project(raw, H) * (frame.shape[1] / 1440)
            xy = mapped("tip_centers_4k")
            if (xy < 0).any() or (xy >= frame.shape[1::-1]).any():
                continue
            options.append(dict(template=name, inliers=int(use.sum()),
                                median_inlier_px=round(float(np.median(err) * frame.shape[1] / 1440), 2),
                                points=xy.tolist(), exclude=mapped("nearby_exclusions_4k").tolist()))
        options.sort(key=lambda result: -result["inliers"])
        if not options or (len(options) > 1 and options[0]["inliers"] < 1.5 * options[1]["inliers"]):
            return None
        return options[0]

class SideLocator:
    def __init__(self):
        cfg=json.loads((CAL/"studs.json").read_text())
        corners=np.float32(cfg['B_side']['tip_centers_4k'])/2
        self.shafts=np.float32([np.vstack([corners,CFG["other"]]), CFG["targets_base"]+CFG["other_base"]])
        ref=cv.resize(cv.imread(str(CAL/'B_side.jpg'),0),(1920,1080),interpolation=cv.INTER_AREA)
        self.mask=np.zeros_like(ref)
        poly=np.int32(CFG["side_mask"])
        cv.fillPoly(self.mask,[poly],255)
        cv.rectangle(self.mask,*CFG["cut"],0,-1)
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
    if all(i>=COUNT for i in hits):return "other",hits.tolist(),support
    if len(hits)>1:return "unknown",hits.tolist(),support
    return LABELS[hits[0]],hits.tolist(),support

def jpeg(image,quality=94):
    ok,data=cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,quality])
    if not ok:raise RuntimeError("JPEG encode")
    return "data:image/jpeg;base64,"+base64.b64encode(data).decode("ascii")

def panel(img,bb,anchors,ids,side):
    x,y,u,v=map(float,bb)
    mx=(x+u)/2
    my=v-(125 if side else 48)
    w,h=(520,416) if side else (440,352)
    left=int(np.clip(mx-w/2,0,1920-w))
    top=int(np.clip(my-h/2,0,1080-h))
    crop=img[top:top+h,left:left+w].copy()
    points=[]
    for i,p in enumerate(anchors):
        ax,ay=(p[0]-left,p[1]-top)
        if 0<ax<w and 0<ay<h and (LABELS[i] in ids or (not side and i<COUNT)):
            points.append([LABELS[i],round(float(ax),1),round(float(ay),1),LABELS[i] in ids])
    return dict(image=jpeg(crop),w=w,h=h,rect=[x-left,y-top,u-x,v-y],marks=points)
