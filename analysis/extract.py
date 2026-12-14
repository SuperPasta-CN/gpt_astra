"""Local export from the six post-reset recordings. No robot or cloud access."""
from pathlib import Path
import csv,json,sys
import numpy as np

def export(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    files=sorted(folder.glob('20??????_??????'))
    assert len(files)==6
    records=[]
    for i,d in enumerate(files,1):
        part='R'+str(i)
        base=json.loads((d/'capture.json').read_text())['start_monotonic']
        for cam in ['top','wrist']:
            a=np.loadtxt(d/(cam+'.csv'),delimiter=',',skiprows=1)
            rel=np.rint((a[:,1]-base)*1e7).astype('int64')
            assert min(np.diff(rel))>0
            np.savetxt(out/(part+'_'+cam+'.txt'),rel,fmt='%d')
        for p in d.glob('*/feedback.jsonl'):
            if not p.stat().st_size:continue
            rows=[json.loads(l) for l in p.read_text().splitlines()]
            result=json.loads((p.parent/'result.json').read_text())
            last=result.get('settled') or result['last']
            err=result.get('error','')
            if result['completed']: typ='complete'
            elif any(k in err for k in ('perimeter','background','intrusion','edge changed','visual shift')):typ='visual'
            elif 'voltage or temperature' in err:typ='electrical_or_thermal'
            elif 'stale' in err or 'late or faulted' in err:typ='timing_or_status'
            elif 'lag before' in err:typ='lag'
            elif 'PermissionError' in err:typ='file_access'
            else: raise ValueError(err)
            speed=np.abs(np.array([r['speed'] for r in rows]))*360/4096
            records.append(dict(part=part,action=p.parent.name.split('_',1)[1],
                begin_ms=rows[0]['video_ms'],end_ms=rows[-1]['video_ms'],writes=result['commands'],
                outcome=typ,reason=err,samples=len(rows),peak_dps=float(speed.max()),
                over10_samples=int((speed.max(axis=1)>10).sum()),
                peak_temp=max(max(r['temperature']) for r in rows),
                jaw_pos=last['pos'][5],jaw_load=last['load'][5],shoulder_load=last['load'][1]))
    records.sort(key=lambda r:(r['part'],r['begin_ms']))
    with (out/'stages.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (folder.parent/'sheep_dual_motion_timestamps.csv').open() as f:
        motion=list(csv.DictReader(f))
    times=np.array([int(r['pts_ms']) for r in motion])
    last=[r for r in motion if r['stage']=='hold_5s']
    assert len(last)==50 and last==motion[-50:] and np.all(np.diff(times[-50:])==100)
    hold=json.loads((files[-1]/'hold_check.json').read_text())
    demo=dict(motion_frames=len(motion),motion_ms=int(times[-1]+100),hold_frames=len(last),
              hold_clip_ms=int(times[-1]-times[-50]+100),readback_count=len(hold),
              readback_duration_s=round(hold[-1]['time']-hold[0]['time'],4),
              readback_span_counts=np.ptp([s['pos'] for s in hold],axis=0).tolist(),
              readback_start_s=round(hold[0]['time'],4),movie_hold_start_s=round((np.loadtxt(files[-1]/'top.csv',delimiter=',',skiprows=1)[int(last[0]['top_frame']),1]-base),4))
    (out/'edit.json').write_text(json.dumps(demo,indent=2)+'\n')
if __name__=='__main__':export(Path(sys.argv[1]),Path(sys.argv[2]))
