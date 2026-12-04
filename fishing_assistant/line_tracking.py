"""Line candidate continuity and a fixed search region per fishing round.

All geometry is normalized to 1280x720. The fixed blue region bounds candidate extraction after a stable acquisition.
A previous frame guides location but never supplies current color.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class LineCandidate:
    color: str = "unknown"
    line: tuple | None = None
    length: float = 0.
    tip: tuple | None = None
    state: str = "await_rod"
    coverage: float = 0.
    display_line: tuple | None = None


def compatible_lines(a,b,angle_degrees=8,distance=12):
    p=np.array(a[:2],float);v=np.array(a[2:],float)-p
    q=np.array(b[:2],float);w=np.array(b[2:],float)-q
    angle=abs((math.atan2(v[1],v[0])-math.atan2(w[1],w[0])+math.pi/2)%math.pi-math.pi/2)
    center=(q+np.array(b[2:],float))/2-p
    perpendicular=abs(v[0]*center[1]-v[1]*center[0])/max(1.,np.linalg.norm(v))
    return angle<math.radians(angle_degrees) and perpendicular<distance


def restrict_to_region(mask, region):
    if region is None:
        return mask
    x1,y1,x2,y2=region
    selected=np.zeros_like(mask)
    selected[y1:y2+1,x1:x2+1]=mask[y1:y2+1,x1:x2+1]
    return selected


class RoundLineRegion:
    """Latch a broad search box after 500 ms; only HUD absence ends a round."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.region=None
        self.last_stamp=None
        self.absent_since=None
        self.cancel_pending()

    def cancel_pending(self):
        self.anchor=None
        self.since=None
        self.sample_at=None
        self.bounds=None
        self.samples=0

    def presence(self, present, stamp):
        if self.last_stamp is not None and stamp<self.last_stamp:
            self.reset()
        if self.absent_since is not None and stamp-self.absent_since>=.5:
            self.reset()
        self.last_stamp=stamp
        if present:
            self.absent_since=None
        else:
            if self.absent_since is None:
                self.absent_since=stamp
            self.cancel_pending()

    def observe(self, line, stamp):
        if self.region is not None:
            return
        if self.sample_at is not None and stamp<=self.sample_at:
            return
        if line is None:
            self.cancel_pending()
            return
        if (self.sample_at is not None and stamp-self.sample_at>.18) or (
                self.anchor is not None and not compatible_lines(self.anchor,line,15,24)):
            self.cancel_pending()
        xs=line[::2];ys=line[1::2]
        box=(min(xs),min(ys),max(xs),max(ys))
        if self.anchor is None:
            self.anchor=line
            self.since=stamp
            self.bounds=box
        else:
            a,b,c,d=self.bounds;x,y,u,v=box
            self.bounds=(min(a,x),min(b,y),max(c,u),max(d,v))
        self.samples+=1
        self.sample_at=stamp
        if self.samples>=4 and stamp-self.since>=.5-1e-9:
            x,y,u,v=self.bounds
            # Fixed screen-space bounds, not a moving mask. Normal rod swing
            # has room, but repeated outliers can never drag this box away.
            self.region=(max(80,x-96),max(170,y-64),min(1200,u+96),min(570,v+64))


class RedLineLock:
    """Reject one-frame geometry jumps; smoothing is display-only."""
    def __init__(self):self.reset()
    def reset(self):
        self.previous=None;self.pending=None;self.count=0;self.misses=0;self.display=None;self.short_count=0
    def update(self,candidate):
        candidates=candidate if isinstance(candidate,list) else [candidate] if candidate is not None else []
        if not candidates:
            self.misses+=1
            self.pending=None;self.count=0
            return None
        rank=lambda c:min(c.length,650)*max(.5,c.coverage)
        matching=[c for c in candidates if self.previous is not None and compatible_lines(self.previous,c.line)]
        candidate=max(matching or candidates,key=rank)
        if self.previous is not None and not matching:
            self.misses+=1
            self.count=self.count+1 if self.pending is not None and compatible_lines(self.pending,candidate.line) else 1
            self.pending=candidate.line
            strong=candidate.length>=240 or (candidate.tip is not None and candidate.length>=100)
            if self.misses<3 or self.count<3 or not strong:return None
            self.display=None
        self.misses=0
        self.previous=candidate.line;self.pending=None;self.count=0
        points=np.array(candidate.line,float).reshape(2,2)
        if points[0,0]>points[1,0]:points=points[::-1]
        raw=points.ravel()
        if self.display is not None:
            old=self.display.reshape(2,2);length=np.linalg.norm(points[1]-points[0])
            self.short_count=self.short_count+1 if length<np.linalg.norm(old[1]-old[0])*.78 else 0
            if self.short_count and self.short_count<=3:
                # A different exposed fragment must not collapse the visible
                # tracked segment. This projection affects the overlay only.
                unit=(points[1]-points[0])/max(1.,length)
                raw=(points[0]+np.outer((old-points[0])@unit,unit)).ravel()
        self.display=raw if self.display is None else self.display*.4+raw*.6
        candidate.display_line=tuple(map(int,np.rint(self.display)))
        return candidate


def coarse_red_seed(mask,min_length=280,return_candidates=False):
    """A long, thin red segment can seed tracking without a rod template."""
    small=cv2.resize(mask[180:570,100:1180],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    small=np.uint8(small>25)*255
    _,labels,stats,_=cv2.connectedComponentsWithStats(small,8)
    width,height,area=stats[:,2],stats[:,3],stats[:,4]
    good=(area>=15)&(np.maximum(width,height)>=max(30,min_length/3))&(area/np.maximum(1,width*height)<.4)
    good[0]=False
    selected=np.uint8(good[labels])*255
    rows=cv2.HoughLinesP(selected,1,np.pi/180,threshold=24,minLineLength=max(35,round(min_length/2)),maxLineGap=10)
    if rows is None:return [] if return_candidates else None
    candidates=[]
    for x,y,u,v in rows.reshape(-1,4):
        angle=math.degrees(math.atan2(abs(int(v-y)),abs(int(u-x))))
        length=2*math.hypot(int(u-x),int(v-y))
        if not 8<angle<88 or length<min_length:continue
        line=(int(x)*2+100,int(y)*2+180,int(u)*2+100,int(v)*2+180)
        a=np.array(line[:2],float);b=np.array(line[2:],float);delta=b-a;normal=np.array([-delta[1],delta[0]])/length
        points=np.linspace(a,b,max(30,int(length/3)))
        def sample(offset):
            xy=np.rint(points+normal*offset).astype(int);xy[:,0]=np.clip(xy[:,0],0,1279);xy[:,1]=np.clip(xy[:,1],0,719)
            return float((mask[xy[:,1],xy[:,0]]>0).mean())
        center=max(sample(-1),sample(0),sample(1))
        if center<.4 or max(sample(-5),sample(5))>.45:continue
        candidates.append(LineCandidate('red',line,length,coverage=center,state='seed_candidate'))
    return candidates if return_candidates else max(candidates,key=lambda c:c.length*c.coverage) if candidates else None



class RedOnlyDecision:
    """Two positive frames enter tap; three negative frames resume default hold."""
    def __init__(self):self.reset()

    def reset(self):
        self.red=False;self.positive=self.negative=0;self.last_stamp=None

    def confirm_red(self,stamp):
        """Accept the tracker's three distinct, stable red acquisition frames."""
        self.red=True;self.positive=2;self.negative=0;self.last_stamp=stamp
        return True

    def update(self,seen,stamp):
        if self.last_stamp is not None and (stamp<self.last_stamp or stamp-self.last_stamp>.18):self.reset()
        if self.last_stamp is not None and stamp<=self.last_stamp:return self.red
        self.last_stamp=stamp
        self.positive=self.positive+1 if seen else 0
        self.negative=0 if seen else self.negative+1
        if self.positive>=2:self.red=True
        if self.negative>=3:self.red=False
        return self.red
