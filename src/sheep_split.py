"""Join the post-reset recordings by capture time, retaining every source frame."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import csv, json, shutil, time, sys
import numpy as np
import av
from PIL import Image, ImageDraw, ImageFont

BASE=Path(__file__).resolve().parents[1]/'runs'/'sheep_20261212_1730'/'sheep_astra_v1'
SOURCES=BASE/'runs'
TZ=timezone(timedelta(hours=8))
CAMS=('top','wrist')
TB=Fraction(1,1000)
def stamp(t):
    return datetime.fromtimestamp(t,TZ).strftime('%Y-%m-%d  %H:%M:%S.%f')[:-3]

def match(a,b):
    # Banded dynamic time warping. Every advance consumes at least one
    # new exposure. A small repeat cost avoids oscillating between neighbours.
    n,m=len(a),len(b)
    width=16
    assert abs(n-m)<width
    trace=np.zeros((n,2*width+1),dtype='int8')
    inf=float('inf')
    old=[inf]*(width*2+3)
    old[width+1]=0.
    for i in range(n):
        new=[inf]*len(old)
        for j in range(max(0,i-width),min(m,i+width+1)):
            k=j-i+width+1
            cost=old[k]
            step=0
            if old[k+1]+.065**2<cost:cost,step=old[k+1]+.065**2,1
            if new[k-1]+.065**2<cost:cost,step=new[k-1]+.065**2,2
            new[k]=cost+float(a[i]-b[j])**2
            trace[i,k-1]=step
        old=new
    i,j=n-1,m-1
    path=[]
    while i>=0 and j>=0:
        path.append((i,j))
        step=int(trace[i,j-i+width])
        i-=int(step!=2)
        j-=int(step!=1)
    assert path[-1]==(0,0)
    return np.array(path[::-1])

def timeline():
    entries=[]
    cursor=0
    for d in sorted(SOURCES.glob('20??????_??????')):
        rows=[np.loadtxt(d/(cam+'.csv'),delimiter=',',skiprows=1) for cam in CAMS]
        for r in rows:assert np.all(r[:,0]==np.arange(len(r))) and np.all(np.diff(r[:,1])>0)
        a,b=rows
        ij=match(a[:,1],b[:,1])
        x,y=a[ij[:,0],1],b[ij[:,1],1]
        assert max(abs(x-y))<.5
        t=(x+y)*.5
        step=np.diff(t)
        gaps=np.minimum(np.diff(x),np.diff(y))>2
        assert np.all(step[~gaps]<2)
        step[gaps]=.1
        pts=np.rint(1000*np.r_[0,np.cumsum(step)]).astype(int)+cursor
        assert np.all(np.diff(pts)>0)
        cursor=int(pts[-1])+100
        print(d.name,len(ij),pts[0],cursor,'skew ms',np.percentile(abs(x-y)*1000,[50,95,100]),'min dt',np.diff(pts).min(),flush=True)
        entries.append((d,rows,ij,pts))
    return entries

class Labels:
    def __init__(self):
        self.width=344
        self.h=38
        self.times={}
        self.bar=[]
        font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',18)
        self.mono=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',19)
        for title in ('俯视','腕部'):
            img=Image.new('L',(self.width,self.h),29)
            draw=ImageDraw.Draw(img)
            draw.text((16,18),title,font=font,anchor='lm',fill=240)
            draw.line((66,10,66,27),fill=100)
            self.bar.append(np.array(img))
        for ch in '0123456789-: .':
            img=Image.new('L',(10,28),29)
            ImageDraw.Draw(img).text((5,14),ch,font=self.mono,anchor='mm',fill=234)
            self.times[ch]=np.array(img)
    def apply(self,planes,n,wall):
        x=n*1280+18
        bar=self.bar[n]
        for k,ch in enumerate(stamp(wall)):
            bar[5:33,82+10*k:92+10*k]=self.times[ch]
        planes[0][16:54,x:x+self.width]=bar
        planes[0][16:54,x:x+4]=184
        for i,p in enumerate(planes[1:]):
            p[8:27,x//2:(x+self.width)//2]=128
            p[8:27,x//2:x//2+2]=((130,61),(68,168))[n][i]

def pixels(frame):
    return [np.frombuffer(p,np.uint8).reshape(p.height,p.line_size)[:,:p.width] for p in frame.planes]

def run():
    start=time.monotonic()
    parts=timeline()
    if '--plan' in sys.argv:return
    labels=Labels()
    tmp=BASE/'sheep_dual_sync.partial.mp4'
    dst=BASE/'sheep_dual_sync.mp4'
    if dst.exists() or tmp.exists():raise FileExistsError('Existing output')
    assert shutil.disk_usage(BASE).free>7_000_000_000
    log=BASE/'sheep_dual_timestamps.csv'
    count=0
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as out, log.open('x',newline='') as fp:
        wr=csv.writer(fp)
        wr.writerow(['pts_ms','run','top_frame','wrist_frame','top_utc8','wrist_utc8','skew_ms'])
        out.metadata['title']='SO-101 | 俯视与腕部同步录像'
        stream=out.add_stream('libx264',rate=10)
        stream.width=2560;stream.height=720;stream.pix_fmt='yuv420p'
        stream.time_base=stream.codec_context.time_base=TB
        stream.codec_context.thread_count=10
        stream.options={'preset':'veryfast','crf':'19','maxrate':'8300k','bufsize':'16600k','g':'30','bf':'0'}
        for d,rows,ij,pts in parts:
            with av.open(str(d/'top.mp4')) as ca,av.open(str(d/'wrist.mp4')) as cb:
                gens=[]
                for src in [ca,cb]:
                    v=src.streams.video[0]
                    v.thread_type='FRAME';v.thread_count=4
                    gens.append(src.decode(v))
                last=[-1,-1]
                frames=[None,None]
                for idx,((i,j),ts) in enumerate(zip(ij,pts)):
                    output=av.VideoFrame(2560,720,'yuv420p')
                    plane=pixels(output)
                    for k,u in enumerate((i,j)):
                        if u!=last[k]:
                            assert u==last[k]+1
                            frames[k]=next(gens[k])
                            f=frames[k]
                            assert f.format.name=='yuv420p' and (f.width,f.height)==(1280,720)
                            assert abs(f.time*1000-(rows[k][u,3]-rows[k][0,3]))<1.1
                            last[k]=u
                        for p,src in zip(plane,pixels(frames[k])):
                            w=src.shape[1]
                            p[:,k*w:(k+1)*w]=src
                        labels.apply(plane,k,rows[k][u,2])
                    output.pts=int(ts);output.time_base=TB
                    if idx==0:output.pict_type=av.video.frame.PictureType.I
                    for pkt in stream.encode(output):out.mux(pkt)
                    wr.writerow([ts,d.name,i,j,stamp(rows[0][i,2]),stamp(rows[1][j,2]),round((rows[0][i,1]-rows[1][j,1])*1000,3)])
                    count+=1
                    if count%1000==0 or count==100:
                        elapsed=time.monotonic()-start
                        print(count,round(elapsed,2),'s',round(count/elapsed,1),'fps',tmp.stat().st_size//1000000,'MB',flush=True)
                assert all(next(g,None) is None for g in gens)
        for pkt in stream.encode():out.mux(pkt)
    tmp.rename(dst)
    print('complete',dst,count,dst.stat().st_size,time.monotonic()-start,flush=True)

if __name__=='__main__':run()
