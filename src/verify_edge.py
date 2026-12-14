"""Offline tests of a fixed background with tracked, slow foreground motion."""
import numpy as np
import cv2
from pathlib import Path
from record_v1 import BASE

class Edge:
    def __init__(self,bg,x):
        self.bg=bg.copy()
        # Only the top of the original toy occluded these dark vertical
        # stripes. Predict the exposed stripes from the fixed reference,
        # never from the live frame. Also check this block independently.
        self.bg[14:24,148:192]=bg[4:14,148:192]
        self.x=x
        self.old=None
        self.t=None

    def measure(self,im,t):
        bg=self.bg
        if (cv2.absdiff(im[14:24,148:192],bg[14:24,148:192])>25).mean()>.05:
            raise RuntimeError('exposed background changed')
        delta=cv2.absdiff(im,bg)>40
        top=delta[:24].copy()
        dx=dy=0
        score=1.
        if delta[:220,:80].mean()>=.07 or delta[:196,-64:].mean()>=.07:
            raise RuntimeError('side perimeter')
        old=self.old
        if old is not None:
            if t-self.t>.36:raise RuntimeError('frame gap')
            change=cv2.absdiff(im,old)>45
            if change.mean()>=.035:raise RuntimeError('scene movement')
            # Fit a single rigid translation in the neighborhood of the head.
            x=self.x
            if x<80 or x>559:raise RuntimeError('outside tracking region')
            templ=old[11:70,x-66:x+66]
            _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(im[0:81,x-77:x+77],templ,cv2.TM_CCOEFF_NORMED))
            dx,dy=loc[0]-11,loc[1]-11
            if score<.88 or np.hypot(dx,dy)>9: raise RuntimeError('foreground not following')
            self.x+=dx
            warp=cv2.warpAffine(old,np.float32([[1,0,dx],[0,1,dy]]),(640,24),borderMode=cv2.BORDER_REPLICATE)
            residual=cv2.absdiff(im[:24],warp)>40
            local=cv2.absdiff(im,old)
            region=slice(self.x-85,self.x+86)
            local[:24,region]=np.minimum(local[:24,region],cv2.absdiff(im[:24],warp)[:,region])
            patch=cv2.boxFilter((local>14).astype(np.float32),-1,(24,24))
            if max(patch[:12].max(),patch[:220,:80].max(),patch[:196,-64:].max())>.52:
                raise RuntimeError('local perimeter movement')
            if (residual&change[:24]).mean()>.022:raise RuntimeError('unexplained movement')
        # Every pixel is checked. Outside the tracked section only the
        # original static background is accepted. Inside, a pixel must agree
        # with that background or with the tracked object in the last frame.
        near=np.abs(np.arange(640)-self.x)<=85
        if old is not None:
            top[:,near]&=residual[:,near]
        else:
            if top[:,~near].mean()>.025:raise RuntimeError('unexpected initial background')
        if old is not None and (top.mean()>.035 or top[:,~near].mean()>.025):
            raise RuntimeError('background intrusion')
        self.old=im
        self.t=t
        return self.x,score,dx,dy

if __name__=='__main__':
    import av
    d=BASE/'20261212_232737'
    bg=cv2.resize(cv2.imread(str(d/'top_start.png'),0),(640,360),interpolation=cv2.INTER_AREA)
    e=Edge(bg,172)
    k=0
    with (d/'top.mp4').open('rb') as f,av.open(f) as c:
        s=c.streams.video[0]
        for folder in sorted(d.glob('234*')):
            if not (folder/'feedback.jsonl').is_file():continue
            import json
            rows=(folder/'feedback.jsonl').read_text().splitlines()
            start=json.loads(rows[0])['video_ms']/1000
            end=json.loads(rows[-1])['video_ms']/1000
            c.seek(int((start-.25)/s.time_base),stream=s)
            for frame in c.decode(s):
                if frame.time<start-.2:continue
                im=cv2.resize(frame.to_ndarray(format='gray'),(640,360),interpolation=cv2.INTER_AREA)
                if e.old is not None and frame.time-e.t>1:
                    assert np.mean(cv2.absdiff(im,e.old)>40)<.01
                    e.t=frame.time-.1
                vals=e.measure(im,frame.time)
                k+=1
                if frame.time>end+.4:break
            print(folder.name,k,vals)
    import copy
    for x in (42,190,370,589):
        probe=copy.deepcopy(e)
        bad=im.copy()
        bad[:51,x:x+34]=255-bad[:51,x:x+34]
        try:probe.measure(bad,e.t+.1)
        except RuntimeError as err: print('stop',x,err)
        else: raise RuntimeError('test missed '+str(x))
