"""Diagnostic checks only. Coordinates below are rough visual readings, never inputs to the match."""
from local_1214 import load_local
import json
import numpy as np
from dual_events_1214 import associate, box, movement
from paired_frames_1214 import OUT, SIDE, TOP, rows, save_csv

# Mid-window readings in the 250x216 native 1080p instrument crops. Inspection occurred
# after detector development. They are not an independent metrology reference.
CLICKS = load_local("CLICKS")
MOVES=[0,25,45,200,225,375,500,600,700,850,950,1050,1150,1300,1475,1575,1590,1777]

def check():
    compare=[]
    for r in rows(SIDE/"tip_events_v3.csv"):
        vid=r["video"]
        if vid not in CLICKS:continue
        x,y=CLICKS[vid][int(r['frame'])]
        xx,yy=x+int(r['left']),y+int(r['top'])
        d=round(float(np.hypot(float(r['x'])-xx,float(r['y'])-yy)),2) if r['x'] else None
        compare.append(dict(video=vid,frame=r['frame'],review_x=xx,review_y=yy,
                            pred_x=r['x'],pred_y=r['y'],approx_px=d))
    save_csv(OUT/"tip_spot_check.csv",compare)
    for v in ("V14","V10"):
        a=[r for r in compare if r['video']==v]
        b=[r['approx_px'] for r in a if r['approx_px'] is not None]
        print(v,len(a),len(b),np.median(b),max(b))
    changes,controls=[],[]
    for prefix in ("","normal_"):
        s=rows(OUT/'V15_scan.csv' if prefix else SIDE/'V14_frames.csv')
        t=rows(OUT/'V17_scan.csv' if prefix else TOP/'V16_frames.csv')
        reg={r['side']:r for r in json.loads((OUT/(prefix+'registration.json')).read_text())}
        ev=rows(OUT/(prefix+'events.csv'))
        def infer(i,j,a):
            sb=[box(s[z]) if 0<=z<len(s) else None for z in range(i-4,i+5)]
            tb=[box(t[z]) if 0<=z<len(t) else None for z in range(j-4,j+5)]
            pred,h,v=associate(np.array(a['side_xy']),np.array(a['top_xy']),sb,tb)
            return pred,round(movement(sb),1),round(movement(tb),1)
        for dt in [-8,-4,-2,0,2,4,8]:
            for e in ev:
                i,j=int(e['side']),int(e['top'])+dt
                if i not in reg:continue
                pred,ds,dtp=infer(i,j,reg[i])
                changes.append(dict(video="V15" if prefix else "V14",frame=i,shift=dt,
                                    baseline=e['geometry'],prediction=pred,same=int(pred==e['geometry'])))
        if prefix:continue
        light=rows(SIDE/'tip_track.csv')
        for i in MOVES:
            e=min(ev,key=lambda r:abs(int(r['side'])-i))
            j=i+int(e['delta'])
            pred,ds,dtp=infer(i,j,reg[int(e['side'])])
            red=max(int(r['red']) for r in light[max(i-4,0):i+5])
            controls.append(dict(frame=i,paired_frame=j,red_max=red,side_shift=ds,top_shift=dtp,
                                 geometry=pred,triggered=int(red>=10 and pred.startswith('P'))))
    for k in [0,2,4,8]:
        sub=[r for r in changes if abs(r['shift'])==k]
        print('Shift',k,'same',sum(r['same'] for r in sub),'of',len(sub))
    print('Motion controls',len(controls),'geometry',sum(r['geometry']!='unknown' for r in controls),
          'triggered',sum(r['triggered'] for r in controls))
    save_csv(OUT/'time_sensitivity.csv',changes)
    save_csv(OUT/'motion_controls.csv',controls)

if __name__=='__main__':
    check()
