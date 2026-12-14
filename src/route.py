"""Session-specific candidate poses. Offline geometric checks, no hardware access."""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull

BASE=Path(__file__).resolve().parents[2]
MODEL=BASE/'SO-ARM100-main/Simulation/SO101/so101_new_calib.xml'
CAL=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/follower_01.json'
cal=sorted(json.loads(CAL.read_text()).values(),key=lambda x:x['id'])
lo,hi=np.array([[c['range_min'],c['range_max']] for c in cal]).T
mid=(lo+hi)/2
mid[5]=lo[5]
RAD=360/4096
START=np.array([1925,1351,2600,2440,2141,1352])
def degrees(raw):
    return (np.asarray(raw)-mid)*(360/4095)
def counts(q):
    return np.rint(np.asarray(q)*(4095/360)+mid).astype(int)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def check_counts(raw):
    require(np.all((lo+3<=raw)&(raw<=hi-3)),'position out of calibrated range')
def line(a,b):
    count=int(np.max(np.abs(b-a)))
    return np.rint(np.linspace(a,b,count+1)[1:]).astype(int)

POSES={
    'test': [ ('raise_tip', [*degrees(START)[:3],32.9,*degrees(START)[4:]]) ],
    'approach': [
        ('above',[-39,-8,22.5,0,-12,58]),
        ('approach',[-39,17,16.5,-16,-12,58]),
    ],
    'reach': [
        ('line_up',[-39,30,10,-20,-12,58]),
        ('reach',[-39,43,-3,-19,-12,58]),
    ],
    'close': [('close',[-39,43,-3,-19,-12,1.4])],
    'verify': [('verify',[-39,38,-2.2,-18,-12,1.4])],
    'lift': [
        ('lift',[-39,22,5,-14,-12,1.4]),
        ('higher',[-37,2,16,-10,-12,1.4]),
        ('clear',[-32,-16,24,-8,-12,1.4]),
    ],
    'carry': [
        ('cross',[-12,-22,25,-7,-12,1.4]),
        ('over',[17,-22,25,-7,-12,1.4]),
        ('lower',[17,-4,24,-6,-12,1.4]),
    ],
    'release':[('release',[17,-4,24,-6,-12,36])],
    'clear':[('back',[17,-21,26,-7,-12,36])],
}
def initial(name):
    if name=='approach':
        return np.array([1651,1844,2263,2082,1938,1909])
    keys=list(POSES)
    i=keys.index(name)
    return counts(POSES[keys[i-1]][-1][1]) if i else START.copy()

def inspect(route,start):
    model=mj.MjModel.from_xml_path(str(MODEL))
    d=mj.MjData(model)
    verts={}
    for g in range(model.ngeom):
        if model.geom_group[g]!=2 or model.geom_bodyid[g]<3: continue
        mesh=model.geom_dataid[g]
        k=model.mesh_vertadr[mesh]
        v=model.mesh_vert[k:k+model.mesh_vertnum[mesh]]
        verts[g]=v[ConvexHull(v).vertices]
    old=np.array(start)
    report=[]
    def tcp(raw):
        d.qpos[:]=np.deg2rad(degrees(raw))
        mj.mj_forward(model,d)
        return d.site('gripperframe').xpos.copy()*1e3
    for name,q in route:
        b=counts(q)
        require(np.max(np.abs(b-old)[:5])*RAD<=35,'excess arm stage')
        path=line(old,b)
        points=np.vstack([old,path])
        require(len(path)>0 and np.max(np.abs(np.diff(points,axis=0)))<=1,'position jump')
        check_counts(points)
        low=1e3
        p0=tcp(old)
        for raw in points:
            p=tcp(raw)
            require(np.all((model.jnt_range[:,0]<=d.qpos)&(d.qpos<=model.jnt_range[:,1])),'model range')
            require(d.ncon==0,f'self contact {name}')
            require(150<=p[0]<=420 and abs(p[1])<=250 and 20<=p[2]<=320,f'workspace {p}')
            for g,v in verts.items():
                z=(d.geom(g).xpos[2]+(v@d.geom(g).xmat.reshape(3,3)[2]).min())*1000
                low=min(low,z)
                require(z>=15,f'table clearance {z}')
                if z<110:
                    xyz=(d.geom(g).xpos+v@d.geom(g).xmat.reshape(3,3).T)*1000
                    require(not np.any((xyz[:,0]>=198)&(xyz[:,1]<=47)&(xyz[:,2]<=110)),f'basket {name}')
        if name=='verify':
            require(20<=p[2]-p0[2]<=30,'trial lift')
        row=dict(stage=name,goal=b.tolist(),n=len(path),xyz_mm=p.round(2).tolist(),min_height_mm=round(float(low),1))
        report.append(row)
        old=b
    return report

if __name__=='__main__':
    report=inspect([p for moves in POSES.values() for p in moves],START)
    for x in report: print(x)
    print('steps',sum(r['n'] for r in report))
