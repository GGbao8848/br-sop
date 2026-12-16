"""Small-template experiment. Match edges in side-view probe crops around red-light windows."""
from local_1214 import load_local
from pathlib import Path
import csv
import cv2 as cv
import numpy as np
from side_tip_1214 import DATA, TRAIN_TIPS, RUN
from check_tip_1214 import events

# 1080p clicks relative to the saved instrument crops in V09. No V10 or V14 sample in bank.
V09 = load_local("V09")

def features(gray):
    """Preserve signed gradients to distinguish reflections, studs and the tapered tool."""
    g = cv.GaussianBlur(gray,(3,3),0)
    dx = cv.Sobel(g,cv.CV_32F,1,0)
    dy = cv.Sobel(g,cv.CV_32F,0,1)
    mag = cv.magnitude(dx,dy)
    return np.dstack((dx,dy,np.minimum(mag,300)))/(mag[:,:,None]+65)

def bank34():
    bank = []
    def add(name,img,x,y):
        patch=img[y-70:y+30,x-60:x+60]
        for angle in (-29,-19,-10,-5,0,5,10,19,29):
            rot=cv.getRotationMatrix2D((60,70),angle,1)
            off=15+18*np.sin(np.deg2rad(angle))
            rot[:,2] += [off-60,40-70]
            tile=cv.warpAffine(patch,rot,(30,44),borderMode=cv.BORDER_REPLICATE)
            bank.append((name,angle,features(tile),off))
    for f,x,y in TRAIN_TIPS:
        img=cv.imread(str(DATA/"images/train"/f"d1214_v15_f{f:05d}.jpg"),0)
        add(f"V15_{f}",img,x,y)
    for f,(x,y) in V09.items():
        add(f"V09_{f}",cv.imread(str(RUN/"V09"/f"{f:04d}.png"),0),x,y)
    return bank

def best(r, img, bank):
    left,top,w,h,cx,cy=(int(r[k]) for k in ('left','top','width','height','center','bottom'))
    if h<150 or w>h*.82:
        return None
    radius=round(.54*w+13)
    x0,x1=max(0,cx-left-radius-15),cx-left+radius+15
    y0,y1=max(0,cy-top-80),cy-top+28
    roi=features(cv.cvtColor(img[y0:y1,x0:x1],cv.COLOR_BGR2GRAY))
    candidates=[]
    for name,angle,t,offset in bank:
        if abs(angle)>14 and w/h<.32:
            continue
        _,score,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(roi,t,cv.TM_CCOEFF_NORMED))
        candidates.append((score,round(left+x0+x+offset),top+y0+y+40,name))
    score,x,y,name=max(candidates)
    return (x,y,round(score,4),name) if score>=.47 else None

def groups(vid):
    if vid=='V14':
        with (RUN/'tip_track.csv').open() as f:
            rows=list(csv.DictReader(f))
        return [[rows[i] for i in g] for g in events(rows)]
    with (RUN/vid/'red.csv').open() as f:
        rows=list(csv.DictReader(f))
    gr=[]
    for r in rows:
        if not gr or int(r['frame'])-int(gr[-1][-1]['frame'])>9:
            gr.append([])
        gr[-1].append(r)
    return [g for g in gr if len(g)>=2]

def test():
    cv.setNumThreads(1)
    bank=bank34()
    results=[]
    tiles=[]
    for vid in ('V14','V10','V12'):
        root=RUN/('tip_samples' if vid=='V14' else vid)
        for g in groups(vid):
            mid=g[len(g)//2]
            def read(r):
                return cv.imread(str(root/(r['frame'].zfill(4)+'.png')))
            picks=[best(r,read(r),bank) for r in g]
            picks=[p for p in picks if p is not None]
            pred=None
            support=0
            if picks:
                pts=np.array([p[:2] for p in picks])
                close=np.linalg.norm(pts[:,None]-pts[None,:],axis=-1)<=6
                mask=close[np.argmax(close.sum(axis=1))]
                support=int(mask.sum())
                if support>=max(2,np.ceil(len(g)*.5)):
                    pred=np.median(pts[mask],axis=0)
            left,top=int(mid['left']),int(mid['top'])
            tag=vid+' '+mid['frame']
            tile=read(mid)
            if pred is not None:
                xy=np.rint(pred-[left,top]).astype(int)
                cv.circle(tile,tuple(xy),8,(0,255,80),1,cv.LINE_AA)
                cv.drawMarker(tile,tuple(xy),(0,255,80),cv.MARKER_CROSS,3,1)
            cv.rectangle(tile,(0,0),(250,23),(15,25,35),-1)
            cv.putText(tile,f"{tag}  {support}/{len(g)}",(4,17),cv.FONT_HERSHEY_SIMPLEX,.52,
                       (230,255,230) if pred is not None else (80,170,255),1,cv.LINE_AA)
            results.append(dict(video=vid,frame=mid['frame'],left=left,top=top,
                                x=pred[0] if pred is not None else '',y=pred[1] if pred is not None else '',
                                support=support,sampled=len(g)))
            tiles.append(tile)
        print(vid,len([r for r in results if r["video"]==vid and r["x"]!='']),
              'of',len([r for r in results if r["video"]==vid]),flush=True)
    with (RUN/"tip_events_v3.csv").open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    while len(tiles)%5:
        tiles.append(tiles[0]*0)
    cv.imwrite(str(RUN/'tip_events_v3.jpg'),np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))

if __name__=='__main__':
    test()
