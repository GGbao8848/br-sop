"""Local streaming gate. Keep raw video writers independent of review load."""
from collections import deque
import threading
import queue
import time
from field_review import Model, register, cv, np, VIEWS
from field_vision import associate, LABELS, COUNT

def flash(img):
    # Cheap proposal only. Re-check in the detected tool ROI before counting.
    a=img[:950,250:1470]
    mask=cv.inRange(a,(0,0,171),(139,109,255))
    if cv.countNonZero(mask)<10:return None
    y,x=np.nonzero(mask)
    if len(x)>5000:return None
    valid=a[y,x,2].astype('int16')-a[y,x,1]>85
    x,y=x[valid],y[valid]
    if len(x)<10:return None
    cells=np.bincount((y//5)*250+x//5,minlength=250*190).reshape(190,250)
    _,score,_,pos=cv.minMaxLoc(cv.boxFilter(cells.astype('float32'),-1,(3,3),normalize=False,borderType=cv.BORDER_CONSTANT))
    return np.array(pos) if score>=10 else None

def align(side,top,at):
    # Compare changes in the two images over the same few seconds, allowing
    # for independent decode delays. No reliable peak means no green.
    s=np.asarray(side);t=np.asarray(top)
    if min(len(s),len(t))<36:return None
    stop=min(at+.15,t[-1,0]-.42,s[-1,0])
    start=max(stop-5,s[0,0],t[0,0]+.42)
    if stop-start<1.2 or stop<at-.7:return None
    times=np.arange(start,stop,.04)
    a=np.interp(times,s[:,0],s[:,1])
    shifts=np.arange(-10,11)*.04
    b=np.interp(times[None,:]+shifts[:,None],t[:,0],t[:,1])
    a-=a.mean();b-=b.mean(1,keepdims=True)
    if a.std()<.12:return None
    score=b@a/np.maximum(np.linalg.norm(b,axis=1)*np.linalg.norm(a),1e-6)
    k=int(score.argmax())
    if k in (0,len(score)-1) or score[k]<.40 or score[k]-score[abs(shifts-shifts[k])>.19].max()<.035:return None
    return float(shifts[k])

def window(buf,t):
    if not buf:return None
    i=min(range(len(buf)),key=lambda j:abs(buf[j][0]-t))
    if i<4 or i+4>=len(buf) or abs(buf[i][0]-t)>.05:return None
    part=buf[i-4:i+5]
    if any(b[0]-a[0]>.08 or (a[1]>0 and b[1]>0 and not 0<b[1]-a[1]<=75)
           for a,b in zip(part,part[1:])):return None
    return [row[2] for row in part]

def judge(models,frames):
    boxes={};points={}
    for v in VIEWS:
        seq=frames[v]
        m=models[v]
        # Test centre first to cheaply reject background red.
        detections=[None]*9
        lights=0
        for i in [4,3,5,2,6,1,7,0,8]:
            b,red,_=m.predict(seq[i])
            if len(b)!=1:return None,"工具框不唯一或缺失"
            if v=="side":
                if red>=10:lights+=1
                if i==6 and not lights:return None,""
            detections[i]=b[0]*1.5
        if v=="side" and lights<3:return None,""
        boxes[v]=detections
        xy,_=register(m.loc,v,seq[4])
        if xy is None:return None,"该动作配准不足"
        points[v]=xy
    key,hits,votes=associate(points["side"],points["top"],boxes["side"],boxes["top"])
    if key=="other":return None,"非目标点，未计入"
    if key not in LABELS[:COUNT]:return None,"未停稳或位置不唯一"
    return key,""

class Live:
    def __init__(self):
        self.lock=threading.Lock()
        self.tasks=queue.Queue(maxsize=2)
        self.models=None
        self.reset()
        self.inputs=queue.Queue(maxsize=14)
        threading.Thread(target=self.ingest,daemon=True).start()
        threading.Thread(target=self.worker,daemon=True).start()

    def submit(self,v,img,at,pts):
        try:self.inputs.put_nowait((v,img,at,pts))
        except queue.Full:self.note="采集忙，未确认的点保持黄色"

    def ingest(self):
        while True:
            packet=self.inputs.get()
            try:self.feed(*packet)
            except Exception:self.note="实时分析异常，未确认的点保持黄色"

    def reset(self):
        with self.lock:
            self.generation=getattr(self,'generation',0)+1
            self.origin=time.monotonic()
            self.checked=set()
            self.note="等待双路确认"
            self.buffers={v:deque(maxlen=48) for v in VIEWS}
            self.motion={v:deque(maxlen=165) for v in VIEWS}
            self.previous={v:deque(maxlen=4) for v in VIEWS}
            self.offsets={v:deque(maxlen=75) for v in VIEWS}
            self.hits=deque(maxlen=12)
            self.pending=None
            self.cooldown=0
            self.waiting=False

    def feed(self,v,img,at,pts):
        small=cv.cvtColor(cv.resize(img,(224,126)),cv.COLOR_BGR2GRAY)
        loc=flash(img) if v=="side" else None
        with self.lock:
            if at<self.origin:return
            buf=self.buffers[v]
            if pts>0:
                self.offsets[v].append(at-pts/1000)
                at=pts/1000+float(np.median(self.offsets[v]))
                if buf and at<=buf[-1][0]:
                    self.offsets[v].clear()
                    buf.clear()
                    self.motion[v].clear()
                    self.previous[v].clear()
                    self.hits.clear()
                    self.pending=None
                    self.waiting=False
            if buf and at-buf[-1][0]>.35:
                self.pending=None;self.hits.clear()
                self.waiting=False
                self.motion[v].clear();self.previous[v].clear()
                buf.clear()
            buf.append((at,pts,img))
            prev=self.previous[v]
            if prev:self.motion[v].append((at,float(np.minimum(cv.absdiff(small,prev[0]),65).mean())))
            prev.append(small)
            if v!="side":return
            if loc is not None and at>=self.cooldown and not self.waiting:
                self.hits.append((at,loc))
                near=[u for u,p in self.hits if at-u<.22 and np.linalg.norm(p-loc)<3.5]
                if len(near)>=3 and self.pending is None:
                    self.pending=at+.075
                    self.waiting=True
            if self.pending is None or at<self.pending+.62:return
            center=self.pending
            self.pending=None
            self.hits.clear()
            self.waiting=False
            self.cooldown=center+.35
            item=(self.generation,center,{k:list(a) for k,a in self.buffers.items()},
                  {k:list(a) for k,a in self.motion.items()})
            try:self.tasks.put_nowait(item)
            except queue.Full:self.note="实时处理繁忙，请复核本轮录像"

    def worker(self):
        while True:
            generation,at,buf,motion=self.tasks.get()
            if generation!=self.generation:continue
            try:
                dt=align(motion["side"],motion["top"],at)
                key=None
                note="对时不足，待确认"
                if dt is not None:
                    frames=dict(side=window(buf["side"],at),top=window(buf["top"],at+dt))
                    if any(a is None for a in frames.values()):note="画面不连续，待确认"
                    else:
                        if self.models is None:self.models={v:Model(v) for v in VIEWS}
                        key,note=judge(self.models,frames)
                with self.lock:
                    if generation!=self.generation:continue
                    if key:
                        self.note=key+("  已确认过，不重复计数" if key in self.checked else "  双路确认")
                        self.checked.add(key)
                    elif note:self.note=note
            except Exception as exc:
                if generation==self.generation:self.note="复核失败 · "+type(exc).__name__
            finally:
                buf.clear()
                frames=None
