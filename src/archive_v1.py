"""Verify closed recording parts and publish a timestamped local index."""
from record_v1 import BASE
import av,csv,json,numpy as np
from datetime import datetime,timezone,timedelta
def iso(ts):return datetime.fromtimestamp(ts,timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
def inspect(d):
    part={'run':d.name}
    for name in ['top','wrist']:
        a=np.loadtxt(d/(name+'.csv'),delimiter=',',skiprows=1)
        t=a[:,1]
        assert np.all(np.diff(t)>0)
        x=dict(frames=len(t),begin=iso(a[0,2]),end=iso(a[-1,2]),max_gap_s=round(max(np.diff(t)),4),gaps_over_0_4_s=int((np.diff(t)>.4).sum()))
        f=d/(name+'.mp4')
        with f.open('rb') as fp,av.open(fp) as c:
            s=c.streams.video[0]
            first=next(c.decode(s))
            assert first.width==1280 and first.height==720
            c.seek(int((a[-1,3]/1000-.6)/s.time_base),stream=s)
            last=list(c.decode(s))[-1]
            x['last_frame_s']=last.time
            x['first_ms']=int(a[0,3])
            assert abs(last.time-(a[-1,3]-a[0,3])/1000)<.01
        x['file']=f.name
        part[name]=x
    speed=np.zeros(6)
    stages=[]
    for path in sorted(d.glob('*/feedback.jsonl')):
        if not path.stat().st_size:continue
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        speed=np.maximum(speed,np.abs([r['speed'] for r in rows]).max(axis=0)*360/4096)
        last=rows[-1]
        res=json.loads((path.parent/'result.json').read_text())
        stages.append(dict(stage=path.parent.name,start_s=rows[0]['video_ms']/1000,end_s=last['video_ms']/1000,commands=res['commands'],halt=res.get('error')))
    part['stages']=sorted(stages,key=lambda stage:stage['start_s'])
    part['peak_deg_s']=speed.tolist()
    (d/'index.json').write_text(json.dumps(part,indent=2))
    print(d.name,len(stages),part['top'],part['wrist'],speed)
    return part
if __name__=='__main__':
    result=[inspect(d) for d in sorted(BASE.glob('20??????_??????')) if (d/'capture.json').is_file()]
    (BASE/'index.json').write_text(json.dumps(result,indent=2))
