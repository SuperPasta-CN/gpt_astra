"""Validate the composite by timestamp and compare decoded frames with both inputs."""
from sheep_split import *
from sheep_chapters import MOVIE, MARKS

def frame_at(container,t):
    v=container.streams.video[0]
    target=round(t/v.time_base)
    container.seek(target,stream=v)
    for frame in container.decode(v):
        if frame.pts>=target:
            assert abs(frame.time-t)<.0001,(frame.time,t)
            return frame
    raise EOFError(t)

def check():
    with (BASE/'sheep_dual_timestamps.csv').open() as fp:
        rows=list(csv.DictReader(fp))
    pts=np.array([int(r['pts_ms']) for r in rows])
    assert np.all(np.diff(pts)>0)
    err=np.array([abs(float(r['skew_ms'])) for r in rows])
    src={}
    checks={0,len(pts)-1}
    for d in sorted(SOURCES.glob('20??????_??????')):
        ix=[i for i,r in enumerate(rows) if r['run']==d.name]
        checks.update((ix[0],ix[-1],ix[len(ix)//2]))
        assert ix==list(range(ix[0],ix[-1]+1))
        for c in CAMS:
            a=np.loadtxt(d/(c+'.csv'),delimiter=',',skiprows=1)
            ids=np.array([int(rows[i][c+'_frame']) for i in ix])
            assert np.array_equal(np.unique(ids),np.arange(len(a))) and np.all(np.diff(ids)>=0)
            src[d.name,c]=a
    for t in [ms for ms,_ in MARKS]+[4394500,4397000,5006000]:
        checks.add(int(np.argmin(abs(pts-t))))
    av.logging.set_level(av.logging.INFO)
    with av.open(str(MOVIE)) as v:
        s=v.streams.video[0]
        assert len(v.streams)==1 and (s.width,s.height)==(2560,720)
        info=v.dumps_format()
        assert all(name in info for t,name in MARKS)
        print('Movie',s.width,s.height,'frames',s.frames,'duration',v.duration/1e6,flush=True)
        assert abs(v.duration/1000-pts[-1]-100)<2
        actual=np.array([round(p.pts*p.time_base*1000) for p in v.demux(s) if p.pts is not None])
        assert np.array_equal(actual,pts)
    stats=[]
    labels=Labels()
    with av.open(str(MOVIE)) as v:
        v.streams.video[0].thread_count=3
        for i in sorted(checks):
            row=rows[i]
            composite=frame_at(v,pts[i]/1000)
            luma=pixels(composite)[0]
            for k,c in enumerate(CAMS):
                a=src[row['run'],c]
                j=int(row[c+'_frame'])
                assert stamp(a[j,2])==row[c+'_utc8']
                with av.open(str(SOURCES/row['run']/(c+'.mp4'))) as captured:
                    captured.streams.video[0].thread_count=3
                    original=frame_at(captured,(a[j,3]-a[0,3])/1000)
                    x=1280*k
                    diff=luma[56:,x:x+1280].astype('f')-pixels(original)[0][56:]
                    psnr=10*np.log10(255**2/max(.0001,np.mean(diff*diff)))
                    stats.append(float(psnr))
                    assert psnr>25,(i,c,psnr)
                    orig=pixels(original)
                    expected=[np.empty_like(luma),np.empty((360,1280),np.uint8),np.empty((360,1280),np.uint8)]
                    labels.apply(expected,k,a[j,2])
                    area=np.s_[16:54,x+18:x+362]
                    assert np.mean(np.abs(luma[area].astype('f')-expected[0][area]))<8,(i,c,'timestamp mismatch')
    print('Verified every source ID and output PTS;',len(checks),'paired samples; min/median luma PSNR',np.percentile(stats,[0,50]))
    print('skew ms median/p95/p99/max',np.percentile(err,[50,95,99,100]))
    print('File bytes',MOVIE.stat().st_size)
if __name__=='__main__':check()
