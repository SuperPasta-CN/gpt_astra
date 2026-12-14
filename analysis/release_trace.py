"""Recompute the event figure from the private R5 videos. No frame files are written."""
from pathlib import Path
import sys,csv
import av,numpy as np

def trace(d,cam):
    times=np.loadtxt(d/(cam+'.csv'),delimiter=',',skiprows=1)
    with av.open(str(d/(cam+'.mp4'))) as c:
        s=c.streams.video[0]
        c.seek(int(1117/s.time_base),stream=s)
        prev=None
        for f in c.decode(s):
            y=f.planes[0]
            p=np.frombuffer(y,np.uint8).reshape(y.height,y.line_size)[::4,:y.width:4].astype('i')
            ms=round(f.time*1000+times[0,3])
            if ms>1121700:break
            if ms>=1119700 and prev is not None:
                assert ms in times[:,3]
                yield [cam,ms,*[round(100*np.mean(abs(p-prev)>k),5) for k in (25,35,45)]]
            prev=p

if __name__=='__main__':
    with Path(sys.argv[2]).open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['camera','ms','pct25','pct35','pct45'])
        for cam in ('top','wrist'):w.writerows(trace(Path(sys.argv[1]),cam))
