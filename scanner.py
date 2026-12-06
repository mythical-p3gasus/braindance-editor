"""Frame-synchronous 3D object anchors and Cyberpunk-inspired scanner geometry."""
from dataclasses import dataclass
import numpy as np
from slam import AXES, unproject, transform_points

@dataclass(frozen=True)
class ScanFrame:
    seq: int
    rgb: np.ndarray
    depth: np.ndarray
    k: np.ndarray
    pose: np.ndarray
    generation: int
    epoch: int
    metric: bool
    mapped: bool

@dataclass(frozen=True)
class Anchor:
    label: str
    score: float
    xyz: tuple
    distance: float
    metric: bool


def anchor_objects(frame, detections):
    """Estimate a surface anchor from central box samples, not a 3D bounding box."""
    h,w=frame.depth.shape;anchors=[]
    for d in detections[:12]:
        x1,y1,x2,y2=d.box
        # Central 40% of the box reduces background contamination.
        x=int((x1+x2)*.5*w);y=int((y1+y2)*.5*h)
        rx=max(2,int((x2-x1)*w*.2));ry=max(2,int((y2-y1)*h*.2))
        a,b=max(0,x-rx),min(w,x+rx+1);c,e=max(0,y-ry),min(h,y+ry+1)
        patch=frame.depth[c:e,a:b];valid=np.isfinite(patch)&(patch>0)
        if not patch.size or valid.sum()<max(5,patch.size*.35):continue
        z=float(np.median(patch[valid]));stable=valid&(np.abs(patch-z)<max(.08,.2*z))
        if stable.sum()<max(5,valid.sum()*.5):continue
        yy,xx=np.nonzero(stable);uv=np.array([[np.median(xx)+a,np.median(yy)+c]])
        xyz=transform_points(unproject(uv,np.array([z]),frame.k),frame.pose)[0]*AXES
        if np.isfinite(xyz).all():anchors.append(Anchor(d.label,d.score,tuple(xyz),z,frame.metric))
    return tuple(anchors)


def project_anchor(xyz,mvp,w,h):
    clip=mvp@np.array([*xyz,1.],np.float32)
    if not np.isfinite(clip).all() or clip[3]<=.001:return None
    ndc=clip[:3]/clip[3]
    if np.any(np.abs(ndc)>1):return None
    return round((ndc[0]+1)*w*.5),round((1-ndc[1])*h*.5)


def visible_anchors(result,shown_seq,epoch,mapped,live):
    if result is None or shown_seq is None or result.epoch!=epoch:return ()
    if result.mapped!=mapped:return ()
    # A mapped anchor is in world coordinates; do not apply newer labels to old replay frames.
    if result.seq==shown_seq or (mapped and result.seq<=shown_seq):return result.anchors
    return ()


def track_detections(source_rgb, target_rgb, detections):
    """Transport box centers using short-baseline, forward/backward checked LK flow.

    Reject untextured, inconsistent, or offscreen tracks rather than stamping old
    detections onto a different object. Boxes remain approximate translations.
    """
    import cv2
    from vision import Detection
    if source_rgb.shape != target_rgb.shape:return ()
    h,w=source_rgb.shape[:2];scale=min(1.,320/max(w,h));sw=max(1,round(w*scale));sh=max(1,round(h*scale))
    def gray(rgb):return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(sw,sh),interpolation=cv2.INTER_AREA)
    old,new=gray(source_rgb),gray(target_rgb);out=[]
    for d in detections[:12]:
        x1,y1,x2,y2=d.box; a,b,c,e=round(x1*sw),round(y1*sh),round(x2*sw),round(y2*sh)
        if c-a<8 or e-b<8:continue
        mask=np.zeros_like(old);mask[max(0,b):min(sh,e),max(0,a):min(sw,c)]=255
        pts=cv2.goodFeaturesToTrack(old,24,.015,4,mask=mask)
        if pts is None or len(pts)<4:continue
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(15,15),maxLevel=2)
        if nxt is None or ok is None:continue
        back,ok2,_=cv2.calcOpticalFlowPyrLK(new,old,nxt,None,winSize=(15,15),maxLevel=2)
        if back is None or ok2 is None:continue
        v=pts.reshape(-1,2);n=nxt.reshape(-1,2);bck=back.reshape(-1,2)
        valid=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm(v-bck,axis=1)<1.5)&np.isfinite(n).all(axis=1)
        if valid.sum()<max(4,len(v)*.5):continue
        delta=n[valid]-v[valid];shift=np.median(delta,axis=0)
        consistent=np.linalg.norm(delta-shift,axis=1)<3.5
        if consistent.sum()<max(4,len(delta)*.6) or np.linalg.norm(shift)>.22*max(sw,sh):continue
        dx,dy=shift/[sw,sh];box=np.clip([x1+dx,y1+dy,x2+dx,y2+dy],0,1)
        if box[2]-box[0]<.65*(x2-x1) or box[3]-box[1]<.65*(y2-y1):continue
        out.append(Detection(d.label,d.score,tuple(box)))
    return tuple(out)


class ReplayAnchors:
    """Store anchors with the displayed reconstruction, never with a replay index."""
    def __init__(self):self.clear()
    def clear(self):self.cache={};self.epoch=None;self.last_attempt=None
    def update(self,result,scan,shown_seq,epoch,generation,mapped,live,history_seqs):
        if self.epoch!=epoch:self.clear();self.epoch=epoch
        keep=set(history_seqs)
        for seq in tuple(self.cache):
            if seq not in keep:del self.cache[seq]
        if result is not None and result.epoch==epoch and result.mapped==mapped:
            if result.seq in keep:
                self.cache[result.seq]=result.anchors
            if live and shown_seq is not None and result.generation==generation:
                if mapped and result.seq<=shown_seq:
                    self.cache[shown_seq]=result.anchors
                elif not mapped and scan is not None and scan.seq==shown_seq and scan.generation==generation and scan.epoch==epoch and not scan.mapped and 0<scan.seq-result.seq<=30:
                    key=(result.seq,scan.seq,generation)
                    if key!=self.last_attempt:
                        self.last_attempt=key
                        self.cache[shown_seq]=anchor_objects(scan,track_detections(result.rgb,scan.rgb,result.detections))
        return self.cache.get(shown_seq,())
