"""One bounded stage in the continuously recorded 21:35 session."""
from record_v1 import BASE
from route import MODEL,check_counts,counts,degrees,line,require,RAD
from staged import Runner,caps,idle,sync,SPEED,ACC,CLOCK
from capture_pair import ROOT
from feedback import sample,verify_config,validate
import serial,time,cv2,json,numpy as np,mujoco as mj,sys
import threading,atexit
cv2.setNumThreads(1)
from scipy.spatial import ConvexHull
D=BASE/'20261213_001206'
INIT=np.array([1982,1297,2803,2854,2077,1689])
Q=degrees(INIT)
E=Q.copy()
E[2]=67
POSES={
    'fold_frame': [["frame0",[8,-74,55,34,3,11.077]],["frame1",[1,-79,49,56,3,11.077]]],
    'fold_aim': [["aim0",[8,-74,55,34,3,11.077]],["aim1",[1,-77,51,56,3,11.077]]],
    'fold_inward': [["inward0",[16,-15,31,-55,3,11.077]],["inward1",[14,-30,43,-42,3,11.077]],["inward2",[12,-45,50,-24,3,11.077]],["inward3",[10,-57,56,-6,3,11.077]],["inward4",[9,-66,62,10,3,11.077]]],
    'fold_center': [["center0",[16,30,-19,-72,3,11.077]],["center1",[16,20,-7,-68,3,11.077]],["center2",[16,10,5,-65,3,11.077]],["center3",[16,0,16,-63,3,11.077]],["center4",[16,-15,31,-55,3,11.077]]],
    'fold_rest': [["rest0",[14,-30,43,-42,3,11.077]],["rest1",[12,-45,50,-24,3,11.077]],["rest2",[10,-57,56,-6,3,11.077]],["rest3",[9,-66,62,10,3,11.077]]],
    'fold_back': [["back0",[16,39.5,-30,-76,3,11.077]],["back1",[16,36.2,-29,-70,3,11.077]],["back2",[16,30,-19,-72,3,11.077]],["back3",[16,20,-7,-68,3,11.077]],["back4",[16,10,5,-65,3,11.077]],["back5",[16,0,16,-63,3,11.077]]],
    'fold_tuck': [["tuck0",[16,39.5,-39.736,-42,3,11.077]],["tuck1",[16,39.5,-35,-56,3,11.077]],["tuck2",[16,39.5,-30,-76,3,11.077]]],
    'fold_arc': [["arc0",[14,51,-57,-52,3,11.077]],["arc1",[16,48,-54,-49,3,11.077]],["arc2",[16,44,-50,-46,3,11.077]],["arc3",[16,40,-45,-44,3,11.077]],["arc4",[16,36,-40,-42,3,11.077]],["arc5",[16,30,-34,-38,3,11.077]],["arc6",[16,20,-23,-31,3,11.077]]],
    'fold_start': [["start0",[11,59,-62,-69,3,11.077]],["start1",[11,55.2,-62,-56,3,11.077]]],
    'fold_lift': [["lift0",[11,51,-57,-52,3,11.077]],["lift1",[11,48,-54,-49,3,11.077]],["lift2",[11,44,-50,-46,3,11.077]]],
    'ship_mid': [["center",[11,59,-62,-76,3,4.747]]],
    'ship_cross': [["rim",[-10,59,-62,-76,3,4.747]],["above",[16,59,-62,-76,3,4.747]]],
    'ship_rim': [["clear",[-34,59,-62,-76,3,4.747]],["rim",[-10,59,-62,-76,3,4.747]]],
    'ship_center': [["middle",[16,59,-62,-76,3,4.747]]],
    'ship_lift': [["elbow",[-34,59,-39,-84,3,4.747]],["lift",[-34,59,-50,-82,3,4.747]],["high",[-34,59,-59,-78,3,4.747]]],
    'ship_ease': [["relieve",[-34.285714,58.9011,-31.384615,-80.74725,3.03297,4.747]]],
 'rise':[('retract',[-34,52,-28,-80,3,4.747]),('fold',[-34,41,-17,-78,3,4.747]),('raise',[-34,24,0,-75,3,4.747]),('level',[-34,6,19,-75,3,4.747]),('high',[-34,-4,29,-74,3,4.747])],
 'carry':[('rim',[-10,-4,29,-74,3,4.747]),('center',[15,-4,29,-74,3,4.747])],
 'place':[('lower',[15,-4,32,-58,3,4.747])],
 'release':[('open',[11,59,-62,-76,3,36])],
    'high': [["clear",[-34,60,-37,-90,3,4.747]]],
 'necklift':[('lift',[-46,60,-37,-19,3,4.747])],
 'neckup':[('more',[-42,60,-37,-42,3,4.747])],
 'neckout':[('rise',[-35.8,60,-37,-70,3,4.747]),('clear',[-34,60,-37,-89,3,4.747])],
 'neck':[('leftside',[-46.7,55,-28,-13,3,56])],
 'checkneck':[('deeper',[-47.2,60,-37,-9,3,56])],
 'hold':[('hold',[-47.2,60,-37,-9,3,.5])],
    'release_neck': [["open",[-45.55,51,-21,-15.7,1,56]]],
 'bite':[('neck',[-45.55,51,-21,-15.7,1,53]),('bite',[-45.55,51,-21,-15.7,1,.6])],
 'collar':[('wide',[-40.4,39,-2,-17.5,1,53]),('left',[-43,41,-6,-17.8,1,53]),('under',[-45.7,46,-14,-18,1,53])],
    'spread': [["spread",[-40.4,39,-2,-17.5,1,53]]],
    'close2': [["pinch",[-40.4,39,-2,-17.5,1,0.5]]],
    'fore': [["open",[-35.45,14.5,16.5,10,-13,40]],["fore",[-37,20,11,5,-8,40]],["chest",[-38,28,7,-6,-5,40]],["set",[-40.4,39,-2,-17.5,1,40]]],
 'hoof':[('fit',[-35.45,14.5,16.5,10,-13,52]),('pinch',[-35.45,14.5,16.5,10,-13,.7])],
    'toe': [["center",[-36.2,10.1,20,13,-8,52]]],
    'paw': [["approach",[-41,0,28,13,-3,52]],["position",[-41,4,25,18,-5,52]]],
 'tofoot':[('away',[-40,13,22,-19,-64,13]),('above',[-40,1,29,-17,-37,30]),('yaw',[-40,-7,29,-8,-9,47]),('look',[-40,-6,30,0,0,52])],
    'footview': [["free",[-41,24.8,15,-19,-84,11]],["away",[-40,13,22,-19,-64,13]],["above",[-40,1,29,-17,-37,30]],["yaw",[-40,-7,29,-8,-9,47]],["look",[-40,-6,30,0,0,52]]],
 'cup':[('narrow',[-40,19,15,-19,-84,40]),('surround',[-41,21.7,15,-19,-84,28])],
 'catch':[('catch',[-41,24.8,15,-19,-84,17]),('close',[-41,24.8,15,-19,-84,.6])],
    'withdraw': [["out",[-38,34,4,-29,26,40]],["clear",[-38,24,13,-30,3,44]]],
    'side': [["rotate",[-38,17,15,-25,-29,50]],["level",[-38,15,16,-20,-58,51]],["line",[-40,19,15,-19,-84,53]]],
    'letgo': [["ease",[-39.03,42,-7,-23,42,0.7]],["loosen",[-39.03,42,-7,-23,42,38]]],
    'test': [["tension",[-39.03,42,-7,-29,42,0.7]]],
    'probe': [["probe",[-38.6,42,-7,-27,42,0.7]]],
    'adjust': [["widen",[-42.75,31,7,-16.5,3,48]],["angle",[-40.4,35,1,-17,25,48]],["reach",[-40,42,-7,-18,42,48]]],
    'pinch': [["close",[-40,42,-7,-18,42,0.7]]],
    'open': [["open",[-42.75,31,7,-16.5,3,48]]],
    'seat': [["down",[-42.75,26,9.5,-14,3,51]],["ready",[-42.75,31,7,-16.5,3,51]]],
    'close': [["contact",[-42.75,31,7,-16.5,3,1.1]]],
    'approach': [["view",[-42,0,17,5,3,51]],["study",[-43,16,13,-10,3,51]]],
    'focus': [["unfold",[-42,-23,29,15,3,51]],["view",[-42,0,17,5,3,51]],["study",[-43,16,13,-10,3,51]]],
 'tip':[('vertical',E)],
 'turn':[('left',[-27,-65.5,63,71.9,2.6,30.9]),('lift',[-36,-65.5,46,65,3,31])],
 'near':[('arc',[-40,-48,36,35,3,45]),('unfold',[-42,-23,29,15,3,51]),('view',[-42,0,17,5,3,51])],
}
GRASP={'probe','higher','high','carry','place','align','rise','test','necklift','neckup','neckout'}
class View:
    def __init__(self,dest):
        self.dest=dest
        self.latest={}
        self.err=None
        self.done=threading.Event()
        self.refresh()
        self.thread=threading.Thread(target=self.worker,daemon=True)
        self.thread.start()
        atexit.register(self.close)
        self.check()
    def close(self):
        self.done.set()
        self.thread.join(1)
    def worker(self):
        try:
            while not self.done.wait(.012): self.refresh()
        except Exception as e:self.err=e
    def check(self):
        for path in [self.dest,D,BASE,BASE.parent,ROOT/'runs']:
            require(not (path/'STOP').exists(),'stop requested')
        require(not (D/'FINISH').exists(),'closing')
        if self.err:raise self.err
        require(max(CLOCK()-t for t,_ in self.latest.values())<.36,'stale video')
    def refresh(self):
        for k in range(4):
            try:
                with (D/'frames.jsonl').open('rb') as f:
                    f.seek(max(0,f.seek(0,2)-2048))
                    j=json.loads(f.read().rsplit(b'\n',2)[-2])
                break
            except PermissionError:
                if k==3: raise
                time.sleep(.004)
        self.start=j['start']
        new=self.latest.copy()
        for n in ['top','wrist']:
            t,f=j['frames'][n]
            require(0<=CLOCK()-t<.36,'stale camera '+n)
            if n not in self.latest or self.latest[n][0]!=t:
                im=cv2.imread(str(D/f),cv2.IMREAD_REDUCED_COLOR_2)
                require(im is not None and im.shape==(360,640,3),'camera read')
                new[n]=(t,im)
        require(abs(new['top'][0]-new['wrist'][0])<.22,'camera skew')
        self.latest=new
    def snap(self,label):
        self.check()
        for n,(t,im) in self.latest.items():
            require(cv2.imwrite(str(self.dest/(n+'_'+label+'.jpg')),im,[cv2.IMWRITE_JPEG_QUALITY,96]),'image save')

class Geometry:
    def __init__(self,stage):
        m=self.m=mj.MjModel.from_xml_path(str(MODEL))
        self.d=mj.MjData(m)
        self.boot=stage in {'tip','turn'}
        self.neck=stage in {'collar','neck','bite','hold','checkneck','necklift','neckup','neckout','release_neck'}
        self.verts={}
        for g in range(m.ngeom):
            if m.geom_group[g]!=2 or m.geom_bodyid[g]<3: continue
            i=m.geom_dataid[g]
            k=m.mesh_vertadr[i]
            v=m.mesh_vert[k:k+m.mesh_vertnum[i]]
            self.verts[g]=v[ConvexHull(v).vertices]
    def point(self,raw):
        m,d=self.m,self.d
        check_counts(np.asarray(raw))
        d.qpos[:]=np.deg2rad(degrees(raw))
        mj.mj_forward(m,d)
        require(np.all((m.jnt_range[:,0]<=d.qpos)&(d.qpos<=m.jnt_range[:,1])),'joint range')
        require(d.ncon==0,'contact')
        p=d.site('gripperframe').xpos.copy()*1000
        a,b,z=p
        neck_zone=self.neck and 298<a<365 and 250<=b<295 and 26<z<175
        # Narrow path at the left side of the neck, 15 mm farther at most.
        if self.neck and 311<a<350 and 295<=b<310 and 27<z<115:
            require(-49<degrees(raw)[0]<-42,'neck approach angle')
            neck_zone=True
        require((124 if self.boot else 150)<a<420 and (abs(b)<250 or neck_zone) and (14 if self.boot else 24)<z<320,'workspace '+str(p))
        low=500
        for g,v in self.verts.items():
            geom=d.geom(g)
            r=geom.xmat.reshape(3,3)
            h=(geom.xpos[2]+(v@r[2]).min())*1000
            low=min(low,h)
            require(h>(7 if self.boot else 15),'table '+str(h))
            if h<120:
                xyz=(geom.xpos+v@r.T)*1000
                require(not np.any((xyz[:,0]>221)&(xyz[:,1]<78)&(xyz[:,2]<120)),'basket clearance '+str(p))
        # Second geometry hypothesis from the observed jaw plane. This only
        # models the tool mount. No change to servo limits or target angles.
        d.qpos[4]-=np.pi/2
        mj.mj_forward(m,d)
        require(d.ncon==0,'rotated tool contact')
        for g,v in self.verts.items():
            if m.geom_bodyid[g]<6: continue
            geom=d.geom(g)
            xyz=(geom.xpos+v@geom.xmat.reshape(3,3).T)*1000
            low=min(low,xyz[:,2].min())
            require(low>15,'tool clearance '+str(low))
            require(not np.any((xyz[:,0]>221)&(xyz[:,1]<78)&(xyz[:,2]<120)),'tool basket')
        return p,low
    def plan(self,moves,start):
        self.point(start)
        rows=[]
        for name,q in moves:
            b=counts(q)
            require(max(abs(b-start)[:5])*RAD<=35,'segment angle')
            pts=line(start,b)
            require(len(pts)>0,'duplicate waypoint')
            low=500
            for raw in pts:
                p,h=self.point(raw)
                low=min(low,h)
            rows.append(dict(name=name,goal=b.tolist(),steps=len(pts),mm=p.round(1).tolist(),lowest=round(float(low),1)))
            start=b
        return rows

class Control(Runner):
    edge_ref=BASE/'20261212_232737'/'top_start.png'
    def check_border(self):
        from verify_edge import Edge
        stamp,frame=self.pair.latest['top']
        if self.frame_id==stamp:return
        self.frame_id=stamp
        if not hasattr(self,'guard'):
            bg=cv2.resize(cv2.imread(str(self.edge_ref),0),(640,360),interpolation=cv2.INTER_AREA)
            plan=json.loads((self.pair.dest/'plan.json').read_text())
            self.guard=Edge(bg,plan['head_x'])
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        x,score,dx,dy=self.guard.measure(gray,stamp)
        with (self.pair.dest/'edge.jsonl').open('a') as f:
            print(json.dumps(dict(t=stamp,x=x,score=score,dx=dx,dy=dy)),file=f)
    max_speed=150
    min_period=.028
    def grip(self,x):
        require(x['pos'][5]-self.goal[5]>=7 and 36<=x['load'][5]<180,'lost grasp')
        t,f=self.pair.latest['wrist']
        if t==getattr(self,'seen',None):return
        self.seen=t
        gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
        if not hasattr(self,'template'):
            self.template=gray[175:273,212:376].copy()
            require(self.template.std()>16,'no grasp detail')
            self.bad=0
        _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(gray[115:333,152:436],self.template,cv2.TM_CCOEFF_NORMED))
        shift=float(np.linalg.norm(np.array(loc)-60))
        self.bad=self.bad+1 if score<.66 or shift>35 else 0
        with (self.pair.dest/'grip.jsonl').open('a') as f:
            print(json.dumps(dict(t=t,score=score,shift=shift,bad=self.bad)),file=f)
        require(self.bad<2,'visual shift')
    def tracking(self,x):
        err=np.array(x['pos'])-self.goal
        require(np.all(abs(err[[0,3,4]])<=[20,29,22]),'pan/wrist tracking '+str(err))
        require(-25<=err[1]<=67 and abs(x['load'][1])<285,'shoulder '+str(err))
        require(-22<=err[2]<=56 and abs(x['load'][2])<244,'elbow '+str(err))
        require(-22<=err[5]<=34 and abs(x['load'][5])<180,'jaw '+str(err))
        self.xyz,_=self.geom.point(x['pos'])
        if self.tag in GRASP or self.tag.startswith('ship_'):self.grip(x)
    def begin(self,tag,last):
        self.tag=tag
        conf=verify_config(self.s)
        (self.pair.dest/'settings.json').write_text(json.dumps(conf))
        x=self.read()
        idle(x)
        if tag=='tip' and last is None:
            require(x['torque']==[0]*6 and x['pos']==INIT.tolist() and x['goal']==[0]*6,'different rest state')
            sync(self.s,46,[SPEED]*6,2)
            v=self.read()
            require(v['limit']==[SPEED]*6 and v['torque']==[0]*6,'speed readback')
            sync(self.s,41,[ACC]*6,1)
            for _ in range(8):
                time.sleep(.012)
                v=self.read()
                caps(v)
                idle(v)
                require(v['torque']==[0]*6 and v['pos']==x['pos'] and v['goal']==x['goal'],'changed before enable')
            self.send(INIT)
        else:
            caps(x)
            require(x['torque']==last['torque']==[1]*6 and x['goal']==last['goal'],'hold changed')
            require(max(abs(np.array(x['pos'])-last['pos']))<=10,'drift')
            self.goal=np.array(x['goal'])
        x=self.dwell(.4)
        print('START',x['pos'],x['load'],self.xyz.round(1),flush=True)
    def move(self,name,q):
        self.label=name
        period=.04 if self.tag in {'tip','close','pinch','cup','catch','hoof','close2','bite','hold'} else self.min_period
        for b in line(self.goal,counts(q)):
            if self.latest_write:
                time.sleep(.011)
                self.read(True)
                time.sleep(max(0,period-(CLOCK()-self.latest_write)))
            x=self.read(True)
            if CLOCK()-x['t']>.018:
                x=self.read(True)
            if any(max(map(abs,r['speed']))>=150 for r in self.window[-2:]):
                x=self.dwell(.2)
                require(max(map(abs,x['speed']))<100,'velocity not settled')
            if self.tag in {'close','pinch','cup','catch','hoof','close2','bite','hold'} and (x['pos'][5]-b[5]>27 or abs(x['load'][5])>=116):
                print('Contact',x['pos'][5],x['load'][5],flush=True)
                self.contact=True
                break
            if x['pos'][1]-b[1]>66 or x['pos'][2]-b[2]>55:
                x=self.dwell(.28)
                require(x['pos'][1]-b[1]<=66 and x['pos'][2]-b[2]<=55,'lag before next step')
            self.send(b)
        x=self.dwell(.55)
        print(name,x['pos'],x['load'],self.xyz.round(1),x['temperature'],flush=True)
        self.pair.snap(name)
        self.window=[]

def run(stage,ref,live):
    dest=D/(time.strftime('%H%M%S_')+stage)
    last=None
    if ref=='init':
        require(stage=='tip','first pose')
        start=INIT
    else:
        require((D/ref).resolve().parent==D.resolve(),'invalid reference')
        last=json.loads((D/ref/'result.json').read_text())['last']
        start=np.array(last['goal'])
    moves=POSES[stage]
    geom=Geometry(stage)
    plan=geom.plan(moves,start)
    print(plan,flush=True)
    if not live:return
    dest.mkdir()
    print('DIR',dest.name,flush=True)
    view=View(dest)
    view.snap('before')
    for n in ['top','wrist']:
        img=cv2.imread(str(D/(n+'_start.png') if not last else D/ref/(n+'_end.jpg')),0)
        cur=cv2.cvtColor(view.latest[n][1],cv2.COLOR_BGR2GRAY)
        if img.shape!=cur.shape:img=cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA)
        diff=cv2.absdiff(cv2.GaussianBlur(img,(9,9),0),cv2.GaussianBlur(cur,(9,9),0))
        print('scene',n,round(float(np.mean(diff>35)),4),flush=True)
        require(np.mean(diff>35)<.018,'scene changed')
    require(last is not None and stage.startswith('fold_'),'fold only')
    if ref=='001332_check':
        head=480
    elif ref=='235127_check':
        head=205
    elif ref=='000858_check':
        head=434  # unchanged after side stop, last tracked wrist coordinate
    elif ref in {'000623_ship_cross','000749_check'}:
        # The moving wrist bracket spans columns 360..438 at the top.
        head=399
    else:
        head=json.loads((D/ref/'edge.jsonl').read_text().splitlines()[-1])['x']
    (dest/'plan.json').write_text(json.dumps(dict(reference=ref,plan=plan,head_x=head)))
    with serial.Serial('COM17',1000000,timeout=.04,write_timeout=.04) as bus,(dest/'feedback.jsonl').open('x') as log:
        c=Control(bus,view,log)
        c.geom=geom
        out={'completed':False}
        try:
            c.begin(stage,last)
            for name,q in moves:
                c.move(name,q)
                if getattr(c,'contact',False): break
            out['completed']=True
        except Exception as e:
            out['error']=repr(e)
            print('HALT',repr(e),flush=True)
        finally:
            out['last']=c.last
            out['peak']=c.peak.tolist()
            out['commands']=c.sent
            time.sleep(.48)
            try:
                v=sample(bus)
                out['settled']=v
                if c.goal is not None and v['goal']==list(c.goal):
                    idle(v)
                    caps(v)
                    validate(v,max_speed=c.max_speed)
                    out['last']=v
            except Exception as e:out['post_error']=repr(e)
            (dest/'result.json').write_text(json.dumps(out,indent=2))
            print('sent',c.sent,'peak',c.peak.round(2),'last',out['last'],flush=True)
            view.snap('end')
    if not out['completed']:raise SystemExit(2)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],sys.argv[3:]==['--live'])
