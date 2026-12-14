"""Re-cut the dual recording using the joint encoders on the camera clock."""
from sheep_split import BASE,SOURCES,TB,CAMS,Labels,pixels,stamp,match
from sheep_chapters import append_index
import av,numpy as np,csv,json,time,sys,shutil

NAME='sheep_dual_motion'
MOVIE=BASE/(NAME+'.mp4')
MAP=BASE/(NAME+'_timestamps.csv')
CHAPTERS={'214015_tip':'展开机械臂','214432_approach':'接近小羊','214913_adjust':'调整夹爪',
          '215335_withdraw':'从侧面试抓','215849_tofoot':'调整到前蹄','220312_fore':'移向前胸',
          '232850_spread':'转向下颌','233508_neck':'深入颈侧','233556_hold':'夹住小羊',
          '233657_necklift':'提起小羊','235551_ship_lift':'抬高前臂','235740_ship_rim':'横移到篮口',
          '001001_release':'松爪落篮','001405_fold_start':'收回机械臂','002116_fold_frame':'腕部对准小羊'}

def windows(f):
    rows=[json.loads(l) for l in f.read_text().splitlines()]
    if not rows:return []
    res=json.loads((f.parent/'result.json').read_text())
    tail=res.get('settled') or res['last']
    p=np.array([r['pos'] for r in rows])
    t=np.array([r['t'] for r in rows])
    # Keep a step when its local trajectory exceeds the one-tick noise floor.
    active=[]
    for i in np.where(np.any(np.diff(p,axis=0)!=0,axis=1))[0]:
        a,b=np.searchsorted(t,[t[i]-.17,t[i]+.19])
        if np.ptp(p[a:b],axis=0).max()>=3:
            active.append([t[i],t[i+1]])
    # If a motion was stopped while the servo was still moving, the next
    # sample is the settled position ~0.5s later, not a second move.
    if np.max(abs(np.array(tail['pos'])-p[-1]))>=2 and tail['t']>t[-1]:
        active.append([t[-1],min(t[-1]+.19,tail['t'])])
    groups=[]
    for a,b in active:
        if not groups or a-groups[-1][1]>.39:groups.append([a,b])
        else:groups[-1][1]=b
    if f.parent.name=='001001_release':
        # Top camera shows the toy falling and settling through 1121.39s.
        groups[-1][1]=t[-1]+.73
    if f.parent.name=='214015_tip':
        # Slow start with several small steps between larger encoder changes.
        idx=np.flatnonzero(np.diff(p[:,2]))
        groups=[[t[idx[0]],t[idx[-1]+1]]]
    return [(a-.10,b+.12) for a,b in groups]

def plan():
    parts=[];marks=[];offset=0;err=[]
    for d in sorted(SOURCES.glob('20??????_??????')):
        start=json.loads((d/'capture.json').read_text())['start_monotonic']
        cuts=sorted((a,b,f.parent.name) for f in d.glob('*/feedback.jsonl') for a,b in windows(f))
        if not cuts:continue
        source=[np.loadtxt(d/(c+'.csv'),delimiter=',',skiprows=1) for c in CAMS]
        a,b=source
        ij=match(a[:,1],b[:,1])
        tm=.5*(a[ij[:,0],1]+b[ij[:,1],1])
        assert np.all(np.diff(tm)>0)
        print(d.name,len(cuts))
        last=''
        for t0,t1,name in cuts:
            take=(tm>=t0)&(tm<=t1)
            ids=ij[take]
            assert len(ids)>1,(name,t0,t1)
            if name!=last and name in CHAPTERS:marks.append((offset,CHAPTERS[name]))
            last=name
            timing=tm[take]
            pts=np.rint((timing-timing[0])*1000).astype(int)+offset
            skew=1000*(a[ids[:,0],1]-b[ids[:,1],1])
            err.extend(abs(skew))
            if '--detail' in sys.argv:print(name,round(t0-start,2),round(t1-start,2),len(ids),int(pts[0]),int(pts[-1]),round(max(abs(skew)),1))
            parts.append((d,source,ids,pts,name))
            offset=int(pts[-1])+100
    assert name=='002116_fold_frame'
    # Use consecutive real exposures directly following the last wrist move.
    k=np.searchsorted(tm,t1,side='right')
    hold=ij[k:k+50]
    assert len(hold)==50 and np.all(hold[0]==ids[-1]+1) and np.all(np.diff(hold,axis=0)==1)
    assert abs(tm[k+49]-tm[k]-4.9)<.02
    marks.append((offset,'任务完成 · 篮中小羊'))
    parts.append((d,source,hold,offset+np.arange(50)*100,'hold_5s'))
    err.extend(abs(a[hold[:,0],1]-b[hold[:,1],1])*1000)
    offset+=5000
    print('Duration',offset,'clips',len(parts),'pairs',len(err),'skew',np.percentile(err,[50,95,99,100]),marks,flush=True)
    return parts,marks

def decode(src,cam,indices):
    v=src.streams.video[0]
    def target(i):return int(round((cam[i,3]-cam[0,3])*.001/v.time_base))
    src.seek(target(indices[0]),stream=v)
    gen=src.decode(v)
    f=next(gen)
    for i in indices:
        want=target(i)
        while f.pts<want:f=next(gen)
        assert f.pts==want and f.format.name=='yuv420p',(f.pts,want,i)
        yield f

def encode(parts,marks):
    tmp=MOVIE.with_suffix('.partial.mp4')
    assert not any(p.exists() for p in (MOVIE,tmp,MAP))
    assert shutil.disk_usage(BASE).free>1500000000
    start=time.monotonic()
    labels=Labels()
    count=0
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as out,MAP.open('x',newline='') as log:
        wr=csv.writer(log)
        wr.writerow(['pts_ms','run','top_frame','wrist_frame','top_utc8','wrist_utc8','skew_ms','clip','stage'])
        out.metadata['title']='SO-101 | 小羊入篮 · 双视角动作版'
        v=out.add_stream('libx264',rate=10)
        v.width=2560;v.height=720;v.pix_fmt='yuv420p'
        v.time_base=v.codec_context.time_base=TB
        v.codec_context.thread_count=10
        v.options={'preset':'veryfast','crf':'18','maxrate':'8900k','bufsize':'17800k','g':'30','bf':'0'}
        for n,(d,rows,ij,pts,name) in enumerate(parts):
            with av.open(str(d/'top.mp4')) as left,av.open(str(d/'wrist.mp4')) as right:
                for src in [left,right]:
                    src.streams.video[0].thread_type='FRAME'
                    src.streams.video[0].thread_count=4
                dec=[decode(src,rows[k],ij[:,k]) for k,src in enumerate([left,right])]
                for z,((i,j),ts) in enumerate(zip(ij,pts)):
                    f=av.VideoFrame(2560,720,'yuv420p')
                    tile=pixels(f)
                    for k,r in enumerate((rows[0][i],rows[1][j])):
                        frame=next(dec[k])
                        for dest,orig in zip(tile,pixels(frame)):
                            w=orig.shape[1]
                            dest[:,k*w:(k+1)*w]=orig
                        labels.apply(tile,k,r[2])
                    f.pts=int(ts);f.time_base=TB
                    if z==0:f.pict_type=av.video.frame.PictureType.I
                    for packet in v.encode(f):out.mux(packet)
                    wr.writerow([ts,d.name,i,j,stamp(rows[0][i,2]),stamp(rows[1][j,2]),round((rows[0][i,1]-rows[1][j,1])*1000,3),n,name])
                    count+=1
                for gen in dec:gen.close()
            if n%10==0:print('clip',n,name,'frames',count,'seconds',round(time.monotonic()-start,1),flush=True)
        for packet in v.encode():out.mux(packet)
    with tmp.open('r+b') as fp:append_index(fp,marks)
    tmp.rename(MOVIE)
    print('Done',MOVIE,MOVIE.stat().st_size,count)

if __name__=='__main__':
    data=plan()
    if '--render' in sys.argv:encode(*data)
