"""Fast bright red spot on a dark instrument housing; no side model or pose."""
import cv2 as cv
import numpy as np


def lamp(frame):
    # Sampling grid relative to the uncropped 16:9 feed.
    h,w=frame.shape[:2]
    x0,y0=w//4,h//20
    small=cv.resize(frame[y0:h-y0,x0:17*w//20],(576,486),interpolation=cv.INTER_NEAREST)
    b,g,r=cv.split(small)
    contrast=cv.subtract(r,cv.max(b,g))
    mask=cv.bitwise_and(cv.compare(r,175,cv.CMP_GT),cv.compare(contrast,48,cv.CMP_GT))
    # Orange keys and reflective clothing have far more green than blue.
    mask=cv.bitwise_and(mask,cv.compare(cv.subtract(g,b),36,cv.CMP_LE))
    # Exclude the foreground below the workbench, including glossy labels.
    mask[435:]=0
    if cv.countNonZero(mask)>5000:return None
    count,_,stats,cent=cv.connectedComponentsWithStats(mask)
    best=None
    for i in range(1,count):
        x,y,dx,dy,z=stats[i]
        if z>48 or max(dx,dy)>12:continue
        u,v=map(int,cent[i])
        if not (6<=u<570 and 6<=v<480):continue
        sat=int(contrast[y:y+dy,x:x+dx].max())
        bright=int(r[y:y+dy,x:x+dx].max())
        if sat<58 or (bright<230 and sat<100) or bright<200:continue
        if z==1 and (bright<240 or np.count_nonzero(contrast[v-2:v+3,u-2:u+3]>48)<3):continue
        dark=np.mean(small[v-6:v+7,u-6:u+7].max(axis=2)<100)
        if dark<.4:continue
        score=sat*dark
        if best is None or score>best[0]:best=score,(480+2*u,54+2*v)
    return best[1] if best else None
