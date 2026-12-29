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
sys.path.insert(0,str(Path(__file__).resolve().parent))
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


def gray(frame, width=1440):
    if frame is None or frame.shape[1] * 9 != frame.shape[0] * 16:
        raise ValueError("Expected an uncropped 16:9 frame")
    return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (width, width * 9 // 16), interpolation=cv.INTER_AREA)


def valid_axes(dx, dy):
    # Rotation is free, reflections, extreme foreshortening and shear are not.
    axes = np.column_stack((dx,dy))
    if not np.isfinite(axes).all() or np.linalg.det(axes) <= 0:
        return False
    major, minor = np.linalg.svd(axes, compute_uv=False)
    return 55 < minor and major < 145 and major < 1.45 * minor


class Locator:
    def __init__(self, folder, config=None, *, width=1440):
        self.width = width
        self.sift = cv.SIFT_create(nfeatures=3200 if width == 1440 else 1800, contrastThreshold=0.024)
        self.bf = cv.BFMatcher()
        self.refs = {}
        self.detail = {}
        cfg = json.loads((config or folder / "studs.json").read_text(encoding="utf-8"))
        for name, poly in MASKS.items():
            source=cv.imread(str(folder / (name + ".jpg")))
            ref = gray(source, width)
            if name in CFG.get("fine_exclusions",{}):
                self.detail[name]=cv.resize(cv.cvtColor(source,cv.COLOR_BGR2GRAY),(1920,1080),interpolation=cv.INTER_AREA)
            mask = cv.fillPoly(np.zeros_like(ref), [np.int32(np.array(poly) * (width / 960))], 255)
            key, desc = self.sift.detectAndCompute(ref, mask)
            self.refs[name] = (cfg[name], key, desc)

    def locate(self, frame):
        self.site_matches = None
        width = self.width
        scale = width / 1440
        image = gray(frame, width)
        key, desc = self.sift.detectAndCompute(image, getattr(self,"feature_mask",None))
        options = []
        if desc is None or len(desc) < 2:
            return None
        # A session reference only contains descriptors matched to original
        # calibrated keypoints. Never train it from its own results.
        anchor = getattr(self, "session_ref", None)
        references = list(self.refs.items())
        if anchor is not None:
            references.insert(0, anchor)
        candidates = {}
        site_pairs = None
        for index, (name, (config, ref_key, ref_desc)) in enumerate(references):
            pairs_knn = self.bf.knnMatch(ref_desc, desc, k=2)
            if name=="site_top" and (anchor is None or index!=0):
                site_pairs = pairs_knn
            matches = [m for m, n in pairs_knn
                       if m.distance < 0.72 * n.distance]
            if len(matches) < 24:
                continue
            a = np.float32([ref_key[m.queryIdx].pt for m in matches])
            b = np.float32([key[m.trainIdx].pt for m in matches])
            H, inliers = cv.findHomography(a, b, cv.RANSAC, 3.5 * scale)
            if H is None or inliers.sum() < 24 or inliers.mean() < 0.45:
                continue
            use = inliers.ravel().astype(bool)
            err = np.linalg.norm(project(a[use], H) - b[use], axis=1)
            coverage = cv.contourArea(cv.convexHull(a[use])) / image.size
            # Only the trusted overhead bank can rotate freely.
            p, q, r = project(np.float32([[720, 405], [820, 405], [720, 505]]) * scale, H)
            q, r = p + (q-p)/scale, p + (r-p)/scale
            if getattr(self, "auto_pose", False):
                valid = valid_axes(q-p, r-p)
            else:
                valid = (55 < (q-p)[0] < 140 and 55 < (r-p)[1] < 140
                         and abs((q-p)[1]) < 42 and abs((r-p)[0]) < 42)
            if not (valid and coverage > 0.10 and np.median(err) < 2 * scale):
                continue
            def mapped(field):
                raw = np.float32(config[field]) * (width / 3840)
                return project(raw, H) * (frame.shape[1] / width)
            xy = mapped("tip_centers_4k")
            if not np.isfinite(xy).all() or (xy < 0).any() or (xy >= frame.shape[1::-1]).any():
                continue
            if anchor is not None and index == 0:
                if use.sum() < 80 or np.median(err) > 1.3 * scale:
                    continue
            elif width == 960 and getattr(self, "auto_pose", False) and use.sum() >= 95:
                pairs = [m for m, keep in zip(matches, use) if keep]
                keys = [ref_key[m.queryIdx] for m in pairs]
                current = desc[[m.trainIdx for m in pairs]].copy()
                candidates[name] = (name, (config, keys, current))
            options.append(dict(template=name, inliers=int(use.sum()),
                                turned=bool(abs((q-p)[1])>12 or (q-p)[0]<0),
                                median_inlier_px=round(float(np.median(err) * frame.shape[1] / width), 2),
                                points=xy.tolist(), exclude=mapped("nearby_exclusions_4k").tolist()))
            if anchor is not None and index == 0:
                break
        if not options and site_pairs is not None and getattr(self, "auto_pose", False):
            return self.recover_site(frame,key,desc,site_pairs)
        options.sort(key=lambda result: -result["inliers"])
        if not options or (len(options) > 1 and options[0]["inliers"] < 1.5 * options[1]["inliers"]):
            return None
        result=options[0]
        name=result["template"]
        if name in candidates:
            self.session_ref = candidates[name]
        if name in self.detail and not result["turned"]:
            self.refine_exclusions(frame,result,name)
        return result

    def recover_site(self, frame, key, desc, pairs):
        """Reacquire from the original site reference, never a previous pose."""
        _, ref_key, ref_desc = self.refs["site_top"]
        reverse = self.bf.match(desc, ref_desc)
        matches = [m for m,n in pairs if m.distance < .84*n.distance
                   and reverse[m.trainIdx].trainIdx == m.queryIdx]
        if len(matches) < 24:
            return None
        a = np.float32([ref_key[m.queryIdx].pt for m in matches])
        b = np.float32([key[m.trainIdx].pt for m in matches])
        scale = self.width / 960
        self.site_matches = (a/scale,b/scale)
        return self.fit_site(frame,a,b)

    def fit_site(self,frame,a,b,combined=False):
        config = self.refs["site_top"][0]
        scale = self.width / 960
        H, mask = cv.findHomography(a,b,cv.USAC_MAGSAC,
                                    (3.5 if combined else 3)*scale,maxIters=10000 if combined else 2000)
        if H is None or mask is None or mask.sum() < 24 or mask.mean() < (.15 if combined else .16):
            return None
        use = mask.ravel().astype(bool)
        support = a[use] / scale
        if combined:
            # The same feature can occur at both resolutions.
            if len(np.unique(np.rint(support/4),axis=0)) < 18:
                return None
        if (cv.contourArea(cv.convexHull(support)) < (.14 if combined else .16)*960*540
                or np.ptp(support[:,0]) < 480 or np.ptp(support[:,1]) < 150):
            return None
        err = np.median(np.linalg.norm(project(a[use],H)-b[use],axis=1))
        if not np.isfinite(err) or err > 2*scale:
            return None
        # Check local scale and handedness across the part, including both ends.
        for x,y in ((150,230),(480,270),(810,230),(480,430)):
            p,q,r = project(np.float32([[x,y],[x+50,y],[x,y+50]])*scale,H)/scale
            if not valid_axes(2*(q-p),2*(r-p)):
                return None
        def mapped(field):
            return project(np.float32(config[field])*(self.width/3840),H)*(frame.shape[1]/self.width)
        xy,other = mapped("tip_centers_4k"),mapped("nearby_exclusions_4k")
        if not np.isfinite(xy).all() or not np.isfinite(other).all() or (xy<0).any() or (xy>=frame.shape[1::-1]).any():
            return None
        return dict(template="site_top", recovered=True, inliers=int(mask.sum()),
                    turned=bool(abs((q-p)[1])>6 or (q-p)[0]<0),
                    median_inlier_px=round(float(err)*frame.shape[1]/self.width,2),
                    points=xy.tolist(), exclude=other.tolist())

    def refine_exclusions(self,frame,result,name):
        """Bounded template check only for configured small distractors."""
        image=cv.resize(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),(1920,1080),interpolation=cv.INTER_AREA)
        scale=frame.shape[1]/1920
        for i in CFG["fine_exclusions"][name]:
            x,y=np.rint(np.array(self.refs[name][0]["nearby_exclusions_4k"][i])/2).astype(int)
            u,v=np.rint(np.array(result["exclude"][i])/scale).astype(int)
            if not (16<=u<1904 and 16<=v<1064 and 10<=x<1910 and 10<=y<1070):continue
            tile=self.detail[name][y-10:y+11,x-10:x+11]
            if tile.std()<8:continue
            m=cv.matchTemplate(image[v-16:v+17,u-16:u+17],tile,cv.TM_CCOEFF_NORMED)
            _,score,_,(a,b)=cv.minMaxLoc(m)
            m[max(0,b-2):b+3,max(0,a-2):a+3]=-1
            if score>.77 and score-m.max()>.05 and np.hypot(a-6,b-6)<=4:
                result["exclude"][i]=[float((u+a-6)*scale),float((v+b-6)*scale)]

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
        self.ref=ref
        self.wide_mask=cv.dilate(self.mask,np.ones((701,701),np.uint8))
        self.wide=cv.SIFT_create(nfeatures=8000,contrastThreshold=.012)
        self.keys,desc=self.wide.detectAndCompute(ref,self.mask)
        self.descriptors=self.root_sift(desc)
        self.local_support=0
        self.method=""
        self.prior=None
        self.keyframe=None
        self.round_anchor=None
        self.preview_only=None
        self.corners=cv.goodFeaturesToTrack(ref,600,.008,9,mask=self.mask)

    @staticmethod
    def root_sift(d):
        return np.sqrt(d/np.maximum(d.sum(axis=1,keepdims=True),1e-9))

    def valid_geometry(self,H):
        if H is None or not np.isfinite(H).all():return False
        pts=self.shafts.mean(axis=0)
        # Inspect the local Jacobian throughout the part, including the far ends.
        p=project(pts,H)
        u=(project(pts+[20,0],H)-p)/20
        v=(project(pts+[0,20],H)-p)/20
        if np.any(u[:,0]<.55) or np.any(v[:,1]<.55):return False
        if np.max(np.abs(np.r_[u[:,1],v[:,0]]))>.46:return False
        sv=np.linalg.svd(np.stack([u,v],axis=1),compute_uv=False)
        if sv.min()<.58 or sv.max()>1.55 or np.max(sv[:,0]/sv[:,1])>1.55:return False
        pos=project(self.shafts,H)
        return bool(np.all(pos>=0) and np.all(pos<[1920,1080]))

    def verify_patches(self,image,H):
        # Independent local appearance check on the rectified image. Never
        # snap a single covered point to a nearby edge or tool highlight.
        aligned=cv.warpPerspective(image,H,(1920,1080),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
        anchors=self.shafts.mean(axis=0)
        support=[]
        for idx,(x,y) in enumerate(np.rint(anchors).astype(int)):
            if not (26<=x<1894 and 29<=y<1051):continue
            tpl=self.ref[y-20:y+21,x-17:x+18]
            if tpl.std()<5:continue
            roi=aligned[y-29:y+30,x-26:x+27]
            _,score,_,pos=cv.minMaxLoc(cv.matchTemplate(roi,tpl,cv.TM_CCOEFF_NORMED))
            if score>.61 and np.linalg.norm(np.subtract(pos,9))<7:support.append(idx)
        self.local_support=len(support)
        if len(support)<8 or sum(k<COUNT for k in support)<3:return False
        spread=np.ptp(anchors[support],axis=0)
        return bool(np.all(spread>.38*np.ptp(anchors,axis=0)))

    def wide_fit(self,image):
        key,desc=self.wide.detectAndCompute(image,self.wide_mask)
        if desc is None or len(desc)<2:return None
        good=[m for m,n in self.bf.knnMatch(self.descriptors,self.root_sift(desc),k=2)
              if m.distance<.77*n.distance]
        if len(good)<24:return None
        a=np.float32([self.keys[m.queryIdx].pt for m in good])
        b=np.float32([key[m.trainIdx].pt for m in good])
        H,mask=cv.findHomography(a,b,cv.USAC_MAGSAC,3.)
        if not self.valid_geometry(H) or mask.sum()<24 or mask.mean()<.35:return None
        keep=mask.ravel().astype(bool)
        if cv.contourArea(cv.convexHull(a[keep]))<95000:return None
        err=np.median(np.linalg.norm(project(a[keep],H)-b[keep],axis=1))
        if err>2 or not self.verify_patches(image,H):return None
        xy=project(self.shafts,H).reshape(self.shafts.shape)
        self.prior=H
        # A strong, unoccluded independent fit can anchor later obstructed frames.
        # Keep it in memory only. Never use a tracked frame as a new anchor.
        if self.local_support>=12 and mask.sum()>=45:
            roi=cv.warpPerspective(self.mask,H,(1920,1080),flags=cv.INTER_NEAREST)
            points=cv.goodFeaturesToTrack(image,500,.01,10,mask=roi)
            if points is not None:self.keyframe=(image.copy(),points,H.copy())
        return xy,int(mask.sum()),float(err)

    def verify_visible_part(self,start,image,H,update):
        """Verify the current fit on visible stud neighborhoods in this round."""
        anchors=project(self.shafts.mean(axis=0),H)
        shift=np.linalg.norm(project(anchors,update)-anchors,axis=1)
        if not np.isfinite(shift).all() or shift.max()>12:return False
        aligned=cv.warpPerspective(image,update,(start.shape[1],start.shape[0]),
                                   flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
        support=[]
        for idx,(x,y) in enumerate(np.rint(anchors).astype(int)):
            if not (21<=x<start.shape[1]-21 and 21<=y<start.shape[0]-21):continue
            tpl=start[y-16:y+17,x-16:x+17]
            if tpl.std()<8:continue
            roi=aligned[y-21:y+22,x-21:x+22]
            _,score,_,pos=cv.minMaxLoc(cv.matchTemplate(roi,tpl,cv.TM_CCOEFF_NORMED))
            if score>.77 and np.linalg.norm(np.subtract(pos,5))<=3:support.append(idx)
        if len(support)<6:return False
        if not np.all(np.ptp(anchors[support],axis=0)>.38*np.ptp(anchors,axis=0)):return False
        targets=sum(i<COUNT for i in support)
        if len(support)>=8 and targets>=3:return True
        if targets>=2:
            # Geometrically tracked in this image, but insufficient independent
            # support for a decision. This value must never leave the renderer.
            self.preview_only=project(self.shafts,update@H).reshape(self.shafts.shape)
        return False

    def from_keyframe(self,image):
        start,p,H=self.keyframe
        q,ok,err=cv.calcOpticalFlowPyrLK(start,image,p,None,winSize=(21,21),maxLevel=2)
        good=(ok[:,0]==1)&(err[:,0]<14)&(np.linalg.norm(q-p,axis=2)[:,0]<24)
        if good.sum()<60:return None
        a,b=p[good,0],q[good,0]
        update,sel=cv.findHomography(a,b,cv.USAC_MAGSAC,2.)
        if update is None or sel.sum()<60 or sel.mean()<.65:return None
        use=sel[:,0].astype(bool)
        fit=update@H
        if not self.valid_geometry(fit) or cv.contourArea(cv.convexHull(a[use]))<95000:return None
        err=np.median(np.linalg.norm(project(a[use],update)-b[use],axis=1))
        if err>1:return None
        if not self.verify_patches(image,fit):
            # Require a broadly supported *new* transform, never return H alone.
            if (self.keyframe is not getattr(self,"round_anchor",None) or
                    sel.sum()<100 or sel.mean()<.80 or self.local_support<4 or
                    not self.verify_visible_part(start,image,H,update)):return None
        self.prior=fit
        return project(self.shafts,fit).reshape(self.shafts.shape),int(sel.sum()),float(err)

    def follow(self,image):
        # Re-fit from the immutable reference every time. Never return a cached pose.
        H=self.prior
        aligned=cv.warpPerspective(image,H,(1920,1080),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
        pts=self.corners
        if pts is None:return None
        q,ok,errors=cv.calcOpticalFlowPyrLK(self.ref,aligned,pts,None,winSize=(21,21),maxLevel=2)
        good=(ok.ravel()==1)&(errors.ravel()<22)&(np.linalg.norm(q-pts,axis=2).ravel()<16)
        if good.sum()<40:return None
        a=pts[good,0]
        b=project(q[good],H)
        fit,mask=cv.findHomography(a,b,cv.USAC_MAGSAC,2.5)
        if not self.valid_geometry(fit) or mask.sum()<35 or mask.mean()<.5:return None
        use=mask.ravel().astype(bool)
        if cv.contourArea(cv.convexHull(a[use]))<95000:return None
        err=np.median(np.linalg.norm(project(a[use],fit)-b[use],axis=1))
        if err>1.8 or not self.verify_patches(image,fit):return None
        self.prior=fit
        return project(self.shafts,fit).reshape(self.shafts.shape),int(use.sum()),float(err)

    def locate(self,frame):
        self.preview_only=None
        self.local_support=0
        self.method=""
        if frame is None or frame.shape[:2]!=(1080,1920):return None
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        if self.keyframe is not None:
            result=self.from_keyframe(gray)
            if result is not None:
                self.method="keyframe"
                return result
        if self.prior is not None:
            result=self.follow(gray)
            if result is not None:
                self.method="tracked"
                return result
            self.prior=None
        result=self.near_fit(gray)
        if result is not None:
            self.method="near"
            return result
        result=self.wide_fit(gray)
        if result is not None:self.method="wide"
        return result

    def near_fit(self,gray):
        k1,d1=self.sift.detectAndCompute(gray,self.mask)
        if d1 is None or len(d1)<2:return None
        good=[m for m,n in self.bf.knnMatch(self.d0,d1,k=2) if m.distance<.74*n.distance]
        if len(good)<35:return None
        a=np.float32([self.k0[m.queryIdx].pt for m in good])
        b=np.float32([k1[m.trainIdx].pt for m in good])
        H,use=cv.findHomography(a,b,cv.RANSAC,3.)
        if H is None or use.sum()<35 or use.mean()<.45 or not self.valid_geometry(H):return None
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


class TopLocator:
    """Match current pixels against the selected camera calibration."""
    accepted_template = "B_top"

    def __init__(self, folder):
        self.fast = Locator(folder, width=960)
        self.full = Locator(folder)
        from camera_profile import current
        profile = current()
        local = ROOT / "runs" / "camera_profile.npz"
        if profile is None and local.is_file():
            from camera_profile import CameraProfile
            profile = CameraProfile(local)
        for locator in (self.fast, self.full):
            locator.auto_pose = True
            locator.refs = {"B_top": locator.refs["B_top"]}
            if profile:
                locator.refs["site_top"] = profile.refs[locator.width]
        self.short_diagonal = bool(profile and profile.short_diagonal)
        self.allowed_templates = tuple(self.full.refs)

    def locate(self, frame):
        result = self.fast.locate(frame)
        if (result and result.get("turned")):
            precise = self.full.locate(frame)
            if precise is None or precise["template"] != result["template"]:
                return None
            delta = np.subtract(precise["points"],result["points"])
            if np.linalg.norm(delta,axis=1).max() > 16 * frame.shape[1] / 1920:
                return None
            return precise
        if result and result.get("recovered"):
            return result
        if (result and result["template"] in getattr(self, "allowed_templates", ("B_top",)) and result["inliers"] >= 60
                and result["median_inlier_px"] <= 2.5 * frame.shape[1] / 1920):
            return result
        precise = self.full.locate(frame)
        if precise is not None:
            return precise
        # Both attempts were made on this exact frame. Pool their independent
        # matches in the 960 grid only when neither scale could register alone.
        small = getattr(self.fast,"site_matches",None)
        large = getattr(self.full,"site_matches",None)
        if not isinstance(small,tuple) or not isinstance(large,tuple):
            return None
        a,b = (np.vstack(pair) for pair in zip(small,large))
        return self.fast.fit_site(frame,a,b,combined=True)
