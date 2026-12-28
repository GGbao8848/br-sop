"""Local top-camera calibration. Coordinates are in the normalized 1920x1080 view."""
import json
import base64

import cv2 as cv
import numpy as np


def sample(img):
    return cv.resize(img[276:678,390:1500], (120,48), interpolation=cv.INTER_AREA)


class Scene:
    def __init__(self, polygons=(), reference=None):
        self.polygons = []
        mask = np.zeros((1080,1920),np.uint8)
        for poly in polygons:
            p = np.asarray(poly)
            if (p.ndim != 2 or p.shape[1] != 2 or len(p)<3 or p.dtype.kind not in 'iu'
                    or (p<0).any() or (p >= [1920,1080]).any()
                    or cv.contourArea(p.astype(np.int32)) < 100):
                raise ValueError("遮挡区无效，请沿轮廓依次点击至少三个顶点")
            cv.fillPoly(mask,[p.astype(np.int32)],255)
            self.polygons.append(p.tolist())
        self.contours = [np.int32(p) for p in self.polygons]
        valid = cv.dilate(mask,np.ones((21,21),np.uint8)) == 0
        self.visible = cv.resize(valid[276:678,390:1500].astype(np.float32),
                                 (120,48),interpolation=cv.INTER_AREA)>.99
        if (self.visible.mean()<.45 or min(a.mean() for a in np.hsplit(self.visible,2))<.25
                or valid.mean()<.5):
            raise ValueError("遮挡过大，空台判断区域不足，请调整相机")
        self.masks = {}
        if polygons:
            for w in (960,1440):
                self.masks[w] = cv.resize(valid.astype(np.uint8)*255,(w,w*9//16),
                                          interpolation=cv.INTER_NEAREST)
        if reference is not None:
            a = np.asarray(reference)
            if a.shape != (48,120,3) or a.dtype.kind not in "iu" or a.min()<0 or a.max()>255:
                raise ValueError("无效空台样本")
            reference = a.astype(np.uint8)
        self.reference = reference
        self.lamp_background = None

    def protected(self, point):
        return any(cv.pointPolygonTest(p,tuple(map(float,point)),True) >= -38
                   for p in self.contours)

    def empty(self, img):
        # Compare only visible regions. Require distributed agreement across the bench.
        if self.reference is None:
            return False
        matches = cv.absdiff(sample(img),self.reference).max(axis=2) <= 28
        if matches[self.visible].mean() < .90:
            return False
        for m,v in zip(np.hsplit(matches,4),np.hsplit(self.visible,4)):
            if v.sum() >= 200 and m[v].mean()<.78:
                return False
        return True

    @classmethod
    def learn(cls, polygons, samples):
        if len(samples)<6:
            raise ValueError("空台样本不足")
        scene = cls(polygons,np.median(samples,axis=0).astype(np.uint8))
        for s in samples:
            if (cv.absdiff(s,scene.reference).max(axis=2)[scene.visible]>14).mean()>.025:
                raise ValueError("台面有变化，请清空后重新学习")
        if np.mean(scene.reference[scene.visible])<12 or np.mean(scene.reference[scene.visible])>245:
            raise ValueError("画面过暗或过曝，请检查相机")
        return scene

    def encode(self):
        if self.reference is None:
            raise ValueError("请先学习空台")
        bg = self.lamp_background
        encoded = None if bg is None else base64.b64encode(bg.tobytes()).decode("ascii")
        return json.dumps(dict(version=1, polygons=self.polygons, lamp_background=encoded,
                               reference=self.reference.tolist()))

    @classmethod
    def load(cls,path):
        if not path.exists():
            return None
        data=json.loads(path.read_text(encoding="utf8"))
        if not isinstance(data,dict) or data.get("version")!=1 or data.get("reference") is None:
            raise ValueError("请重新学习空台")
        scene = cls(data["polygons"],data["reference"])
        if data.get("lamp_background") is not None:
            raw = base64.b64decode(data["lamp_background"],validate=True)
            scene.lamp_background = np.frombuffer(raw,dtype=np.uint8).reshape(540,960)
        return scene
