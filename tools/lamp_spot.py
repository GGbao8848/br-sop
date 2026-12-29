"""Lamp detection in a normalized 960x540 sampling grid."""
from dataclasses import dataclass, asdict
import json
from camera_profile import current

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class LampSettings:
    left: int = 0
    top: int = 0
    right: int = 100
    bottom: int = 100
    red: int = 145
    contrast: int = 48
    area: int = 240
    frames: int = 4
    jitter: int = 10
    gap: int = 200
    duration: int = 1600
    rapid: int = 0

    def __post_init__(self):
        for key, (_, lo, hi) in FIELDS.items():
            val = getattr(self, key)
            if type(val) is not int or not lo <= val <= hi:
                raise ValueError(f"{FIELDS[key][0]} 需要 {lo} 到 {hi} 的整数")
        if self.right-self.left < 5 or self.bottom-self.top < 5:
            raise ValueError("检测区域的宽高至少为画面的 5%")
        if self.frames == 2 and not self.rapid:
            raise ValueError("2 帧仅用于快速触发，请勾选快速触发或改为至少 3 帧")
        if self.duration < (self.frames-1)*40 + self.gap:
            raise ValueError("最长亮灯时间过短，请增大或减少帧数")

    def bounds(self):
        return (round(self.left*9.6), round(self.top*5.4),
                round(self.right*9.6), round(self.bottom*5.4))

    def save(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf8")
        tmp.replace(path)


FIELDS = {
    "left": ("左边界 %", 0, 95), "top": ("上边界 %", 0, 95),
    "right": ("右边界 %", 5, 100), "bottom": ("下边界 %", 5, 100),
    "red": ("最低红色亮度", 80, 250), "contrast": ("最低红色差值", 15, 150),
    "area": ("最大亮点面积", 4, 2000), "frames": ("最少亮灯帧数", 2, 20),
    "jitter": ("位置容差 px", 3, 60), "gap": ("允许间隔 ms", 80, 400),
    "duration": ("最长亮灯 ms", 500, 2000),
    "rapid": ("快速触发", 0, 1),
}
DEFAULT = LampSettings()


def load_settings(path):
    if not path.exists():
        return DEFAULT
    return LampSettings(**json.loads(path.read_text(encoding="utf8")))


def _tool_context(image, u, v, masked, bright=255):
    """Calibrated side view: cool backlit display below the red LED."""
    screen = image[v+5:v+40, max(0,u-17):u+18]
    if not screen.size:
        return False
    b,_,r = cv.split(screen)
    cold = cv.inRange(screen, (145,130,0), (255,255,255))
    pixels = cv.countNonZero(cv.bitwise_and(cold, cv.compare(cv.subtract(b,r),12,cv.CMP_GE)))
    if pixels < 16:
        return False
    angled = masked and (pixels < 60 or bright < 245)
    if angled:
        # A rotated handle foreshortens the display to a narrow bright strip.
        strip = cv.inRange(screen, (155,145,120), (255,255,255))
        x,y,w,h = cv.boundingRect(strip)
        if not (3 <= w <= 10 and h >= 23 and y <= 5 and abs(x+w/2-17) <= 10
                and cv.countNonZero(strip) >= .4*w*h):
            return False
    # A phone screen can illuminate fingers red too. Require amber tool trim.
    trim = image[max(0,v-14):v+15, max(0,u-14):u+15]
    housing = cv.inRange(trim, (0,0,0), (74,74,74))
    if cv.countNonZero(housing) < .35 * housing.size:
        return False
    b,g,_ = cv.split(trim)
    warm = cv.inRange(trim, (0,76,110), (255,255,255))
    return cv.countNonZero(cv.bitwise_and(warm, cv.compare(cv.subtract(g,b),35,cv.CMP_GT))) >= (45 if angled else 8)


def lamp(frame, cfg=DEFAULT, info=None, background=None):
    """Return the strongest spot in station coordinates, optionally explain filtering."""
    x0,y0,x1,y1 = cfg.bounds()
    small = cv.resize(frame, (960,540), interpolation=cv.INTER_NEAREST)
    b,g,r = cv.split(small[y0:y1,x0:x1])
    diff = cv.subtract(r,cv.max(b,g))
    mask = cv.bitwise_and(cv.compare(r,cfg.red,cv.CMP_GE),
                          cv.compare(diff,cfg.contrast,cv.CMP_GE))
    mask = cv.bitwise_and(mask,cv.compare(cv.subtract(g,b),36,cv.CMP_LE))
    boxes = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if info is not None:
        info.update(reason="未找到符合亮度和色差的红点", box=None, red=0, area=0)
    profile = current()
    if profile and background is None:
        def allowed(contour):
            x,y,w,h = cv.boundingRect(contour)
            x,y = 2*(x+x0),2*(y+y0)
            return not any(x < right and x+2*w > left and y < bottom and y+2*h > top
                           for left,top,right,bottom in profile.zones)
        boxes = [c for c in boxes if allowed(c)]
    if len(boxes)>160:
        if info is not None:info["reason"]="红色干扰过多，请缩小区域"
        return None
    screen_gate = background is not None and getattr(profile,"short_diagonal",False)
    best, score = None, 0
    for contour in boxes:
        x,y,w,h = cv.boundingRect(contour)
        roi = np.s_[y:y+h,x:x+w]
        area = cv.countNonZero(mask[roi])
        bright = int(r[roi].max())
        sat = int(diff[roi].max())
        u,v = x+x0+w//2,y+y0+h//2
        if background is not None:
            base = int(background[v,u])
            masked = base and bright < max(245,base+48)
            if masked and not (screen_gate and bright >= 230 and sat >= cfg.contrast+37):
                continue
        reason = ""
        if area>cfg.area or max(w,h)>max(12,2.4*cfg.area**.5):
            reason="亮点过大"
        elif min(u-x0,v-y0,x1-u,y1-v)<10 or x==0 or y==0 or x+w>=mask.shape[1] or y+h>=mask.shape[0]:
            reason="亮点碰到边界"
        elif max(w,h)>7 and (area<.43*w*h or max(w,h)>1.8*min(w,h)):
            reason="形状不符合灯点"
        elif bright<cfg.red+min(18,255-cfg.red) or sat<cfg.contrast+13:
            reason="亮度或红色差值不足"
        elif screen_gate and not _tool_context(small,u,v,masked,bright):
            reason="缺少工具背光屏或外壳特征"
        else:
            radius=max(6,w,h)
            patch=small[max(0,v-radius):v+radius+1,max(0,u-radius):u+radius+1]
            hue,s,val=cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
            red_pixels=((hue<12)|(hue>164)) & (s>45) & (val>=cfg.red)
            dark=float(np.mean(val<min(118,bright*.62)))
            if np.count_nonzero(red_pixels)<2:
                reason="红色色相或面积不足"
            elif area>18 and (g[roi].astype(np.int16)-b[roi])[mask[roi]>0].mean()>18:
                reason="偏橙色反光"
            elif (sat < cfg.contrast+37 and (g[roi].astype(np.int16)-b[roi])[mask[roi]>0].mean()>0
                  and not (getattr(profile,"short_diagonal",False) and 3<=area<=10
                           and bright>=245 and sat>=cfg.contrast+28)):
                reason="弱色差反光"
            elif np.mean((hue>=16)&(hue<=37)&(s>100)&(val>120))>.24:
                reason="周围黄橙色反光"
            elif dark<.4:
                reason="背景过亮，局部对比不足"
        if reason:
            if info is not None and best is None and bright>=info["red"]:
                info.update(box=(x+x0,y+y0,w,h),reason=reason,red=bright,area=area)
            continue
        # LED centres clip toward white. Prefer them over saturated red paint.
        blue=int(b[roi][mask[roi]>0].max())
        rank=sat*dark*(1+2*min(1,blue/bright)**2)
        if rank>score:
            score,best=rank,(2*u,2*v)
            if info is not None:
                info.update(box=(x+x0,y+y0,w,h),reason="候选亮点",red=bright,area=area)
    return best
