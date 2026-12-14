"""Recompute the manuscript tables using relative timestamps and stage summaries."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'data'
def align(a,b,penalty=.065,band=16):
    n,m=len(a),len(b)
    assert abs(n-m)<=band
    old={-1:0.0};back={}
    for i in range(n):
        new={}
        for j in range(max(0,i-band),min(m,i+band+1)):
            inf=float('inf')
            v,k=min((old.get(j-1,inf),0),(old.get(j,inf)+penalty**2,1),
                    (new.get(j-1,inf)+penalty**2,2))
            new[j]=v+float(a[i]-b[j])**2
            back[i,j]=k
        old=new
    i,j=n-1,m-1
    path=[]
    while i>=0 and j>=0:
        path.append((i,j));k=back[i,j]
        i-=int(k!=2);j-=int(k!=1)
    assert path[-1]==(0,0)
    return np.array(path[::-1]).T

def summary(x):
    return dict(pairs=len(x),**{k:round(float(v),4) for k,v in zip(['median_ms','p95_ms','p99_ms','max_ms'],np.percentile(x*1000,[50,95,99,100]))},
                above_100ms=int((x>.100).sum()))
def compute():
    with (DATA/'stages.csv').open(encoding='utf8') as f: stages=list(csv.DictReader(f))
    totals={}; errors={};parts=[]
    for i in range(1,7):
        part='R'+str(i)
        a,b=[np.loadtxt(DATA/(part+'_'+cam+'.txt'))*1e-7 for cam in ['top','wrist']]
        n=min(len(a),len(b))
        e={'ordinal':abs(a[:n]-b[:n])}
        ix=np.searchsorted(b,a).clip(1,len(b)-1)
        near=np.where(abs(b[ix]-a)<abs(b[ix-1]-a),ix,ix-1)
        e['nearest']=abs(a-b[near])
        for cost in [0,65,130]:
            x,y=align(a,b,cost/1000)
            e['path'+str(cost)]=abs(a[x]-b[y])
        for k,v in e.items():errors.setdefault(k,[]).append(v)
        s=[r for r in stages if r['part']==part]
        parts.append(dict(part=part,top=len(a),wrist=len(b),stages=len(s),
          stops=sum(r['outcome']!='complete' for r in s),writes=sum(int(r['writes']) for r in s),
          missing_wrist_nearest=len(b)-len(np.unique(near)),
          max_gap_s=round(float(max(np.diff(a).max(),np.diff(b).max())),4),
          **{k:summary(v) for k,v in e.items()}))
    for k,v in errors.items():totals[k]=summary(np.concatenate(v))
    totals['without_R5']={k:summary(np.concatenate(v[:4]+v[5:])) for k,v in errors.items()}
    totals['outcomes']=dict(Counter(r['outcome'] for r in stages))
    for k in ('top','wrist','stages','stops','writes','missing_wrist_nearest'):
        totals[k]=sum(p[k] for p in parts)
    totals['samples']=sum(int(r['samples']) for r in stages)
    totals['over10_samples']=sum(int(r['over10_samples']) for r in stages)
    totals['over10_stages']=sum(int(r['over10_samples'])>0 for r in stages)
    totals['peak_dps']=max(float(r['peak_dps']) for r in stages)
    with (DATA/'release.csv').open() as fp:trace=list(csv.DictReader(fp))
    peaks={}
    for cam in ('top','wrist'):
        peaks[cam]={}
        for k in ('pct25','pct35','pct45'):
            r=max((r for r in trace if r['camera']==cam),key=lambda r:float(r[k]))
            peaks[cam][k]=[int(r['ms']),float(r[k])]
    return dict(totals=totals,parts=parts,peaks=peaks,edit=json.loads((DATA/'edit.json').read_text()))
if __name__=='__main__':print(json.dumps(compute(),indent=2))
