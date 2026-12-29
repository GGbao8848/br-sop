"""Overhead visual presence only. No fastening result or equipment output."""
import cv2 as cv
import numpy as np

# Probe the shaft outward from each stud in the normalized 1920 view.
_angle = np.deg2rad(np.arange(-75,76,5))[:,None,None]
_along = np.arange(-20,225,4)[None,:,None]
_across = np.arange(-18,19,3)[None,None,:]
_dx = np.rint(np.sin(_angle)*_along + np.cos(_angle)*_across).astype(np.int32)
_dy = np.rint(-np.cos(_angle)*_along + np.sin(_angle)*_across).astype(np.int32)


def visible_tools(frame, points, count, scene=None):
    if points is None:
        return {}
    if frame.shape[:2] != (1080,1920):
        frame = cv.resize(frame,(1920,1080))
    candidates = {"蓝":[],"黑":[]}
    for i,point in enumerate(points[:count]):
        if scene is not None and scene.protected(point):
            continue
        x,y = np.rint(point).astype(int)
        if not (25<=x<1895 and 70<=y<1055):
            continue
        # Reject a match on an adjacent stud or a shaft crossing this target.
        if np.any(np.linalg.norm(np.delete(points,i,axis=0)-point,axis=1)<36):
            continue
        X,Y=x+_dx,y+_dy
        valid=(X>=0)&(X<1920)&(Y>=0)&(Y<1080)
        pixels=frame[Y.clip(0,1079),X.clip(0,1919)]
        grey=cv.cvtColor(pixels.reshape(-1,13,3),cv.COLOR_BGR2GRAY).reshape(X.shape)
        clear=(grey[:,:5,3:10]>70).mean(axis=(1,2))>.55
        shaft=grey[:,11:29,3:10]
        dark=(shaft<62).mean(axis=(1,2))
        b,g,r=pixels[:,41:,2:11].astype(np.int16).transpose(3,0,1,2)
        blue=((b>85)&(b-r>38)&(b-g>19)&valid[:,41:,2:11]).mean(axis=(1,2))
        # Black driver has a reflective central strip and a grey socket collar.
        rod=grey[:,27:43]
        stripe=(rod[:,:,2:11].max(axis=2)>120).mean(axis=1)
        sides=(rod[:,:,[0,1,11,12]]<65).mean(axis=(1,2))
        sleeve=((shaft[:,:8]>44)&(shaft[:,:8]<106)).mean(axis=(1,2))
        for name,ok in (("蓝",(dark>.78)&(blue>.34)),
                        ("黑",(dark>.28)&(stripe>.60)&(sides>.73)&(sleeve>.45))):
            if np.any(ok & clear & valid[:,5:41].all(axis=(1,2))):
                candidates[name].append(i)
    # One tool of each kind. Ambiguous candidates stay off.
    result={k:v[0] for k,v in candidates.items() if len(v)==1}
    return result if len(set(result.values()))==len(result) else {}


class Arrival:
    def __init__(self):
        self.previous={}
        self.stamp=-1e9
        self.current={}

    def update(self, at, found):
        stable={}
        if 0 < at-self.stamp < .8:
            stable={k:i for k,i in found.items() if self.previous.get(k)==i}
        self.previous=dict(found)
        self.stamp=at
        self.current=stable
        return stable
