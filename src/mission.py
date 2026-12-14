"""Recorded, guarded point-to-point stages starting from a verified held pose."""
import argparse,json,serial,time,cv2,numpy as np,mujoco as mj
from capture_pair import Pair,ROOT,OUT,CLOCK
from staged import Runner,caps,idle,scene_check
from feedback import verify_config
from route import MODEL,require,counts,degrees,line,inspect,check_counts,RAD

SESSION=ROOT/'runs'/'sheep_20261212_1759'
STAGES={
    'ease': [['unweight',[-37.62,34.8,-6.1,-19.91,3,2.99]]],
    'up': [['test_raise',[-36,34.8,-6.1,-32,3,2.99]],['upward',[-35,34.8,-6.1,-56,3,2.99]]],
    'wrist': [['unload',[-38.3,33.7,-6.1,-15,3,2.99]],['test_raise',[-36,33.7,-6.1,-32,3,2.99]]],
    'lift': [["check_carry",[-38,33.7,-13,-11,3,2.99]],["raise",[-36,33.7,-25,-1,3,2.99]]],
    'relief': [["ease",[-40.3,33.7,-0.9,-15.5,3,2.99]],["elbow",[-38.9,33.7,-8,-12,3,2.99]]],
    'proof': [["proof",[-40,28.6,1.2,-15.5,3,2.99]]],
    'probe': [["check",[-40.6,29.9,1.1,-15,3,2.99]]],
    'seat': [["seat",[-40.85,37.5,-1.2,-16,3,51]]],
    'pinch': [["close",[-40.85,37.5,-1.2,-16,3,0.4]]],
    'align2': [["open",[-39.8,30,1,-18,-8,51]],["cheeks",[-40.85,32.3,4,-16,3,51]]],
    'adjust': [["reset_jaw",[-40,26,5,-16,-8,43]],["adjust",[-44,21,11.7,-10,2,46]]],
    'reopen': [["open",[-39.7,30.76923076923077,-0.17582417582417584,-18.54945054945055,-12,49]]],
    'trial2': [["check",[-39.7,30,0,-18.5,-12,0.55]]],
    'trial': [["verify",[-39.7,34,-1,-19,-12,0.55]]],
    'reach': [["reach",[-39.7,39,-2,-20,-12,58]]],
    'close': [["close",[-39.7,39,-2,-20,-12,0.55]]],
    'position': [('approach',[-39,17,16.5,-16,-12,58]),('align',[-39,30,7,-20,-12,58])],
}
HOLDING={'trial','trial2','probe','proof','relief','lift','cross','lower','wrist','up','ease'}
class Guided(Runner):
    edge_ref=SESSION/'182946_up'/'top_end.png'
    max_speed=150
    min_period=.026
    def start(self,expected,measured,stage):
        self.tag=stage
        self.model=mj.MjModel.from_xml_path(str(MODEL))
        self.d=mj.MjData(self.model)
        self.template=None
        self.seen=None
        self.bad=0
        self.verify_held=stage in HOLDING
        self.vision=(self.pair.dest/'checks.jsonl').open('w',buffering=1)
        conf=verify_config(self.s)
        (self.pair.dest/'settings.json').write_text(json.dumps(conf))
        x=self.read()
        caps(x)
        idle(x)
        require(x['torque']==[1]*6 and x['goal']==list(expected),'hold changed')
        require(max(abs(np.array(x['pos'])-measured))<=10,'encoder change since image')
        self.goal=expected.copy()
        self.active=True
        self.dwell(.35)
        print('READY',self.tag,self.last['pos'],self.last['load'],self.xyz.round(2),flush=True)
    def tracking(self,x):
        delta=np.array(x['pos'])-self.goal
        # Asymmetric positive lag on gravity-loaded shoulder and elbow.
        require(np.all(np.abs(delta[[0,3,4]])<=[20,29,22]),'wrist/pan tracking '+str(delta))
        if self.tag in {'proof','relief','lift','cross','lower'}:
            # Loaded shoulder at standstill: 62 ticks / 260 load units.
            # Allow at most 5 additional counts of deflection. Stop if force rises.
            require(-18<=delta[1]<=67 and abs(x['load'][1])<285,'loaded shoulder '+str(delta))
        else:
            require(-21<=delta[1]<=(61 if self.tag in HOLDING|{'release','back','reopen','adjust','pinch','align2'} else 25),'shoulder tracking '+str(delta))
        if self.tag=='wrist':
            # Only reduce the existing static 57-count elbow error.
            require(-18<=delta[2]<=57 and abs(x['load'][2])<244,'elbow unloading '+str(delta))
        elif self.tag in {'lift','cross','lower'}:
            # Measured loaded elbow deflection 46 steps. Limit additional deflection
            # and stop if the elbow does not move with the commanded trajectory.
            require(-18<=delta[2]<=56 and abs(x['load'][2])<244,'elbow loaded tracking '+str(delta))
            if not hasattr(self,'sample_history'): self.sample_history=[]
            self.sample_history.append((x['t'],self.goal[2],x['pos'][2]))
            self.sample_history=[row for row in self.sample_history if x['t']-row[0]<.6]
            _,start_goal,start_pos=self.sample_history[0]
            if start_goal-self.goal[2]>=11:
                require(start_pos>x['pos'][2],'elbow not following')
        else:
            require(-18<=delta[2]<=(50 if self.tag in HOLDING|{'release','back'} else 42),'elbow tracking '+str(delta))
        require(-21<=delta[5]<=34,'gripper tracking '+str(delta))
        if self.verify_held:
            # This grasp shows the ribbon between the fingers at 1356 ticks,
            # versus the 1352-tick empty closure. Cross-check load and camera.
            require(x['pos'][5]>=self.goal[5]+7 and x['load'][5]>=36,'lost grip')
            require(abs(x['load'][5])<180,'gripper load')
        self.d.qpos[:]=np.deg2rad(degrees(x['pos']))
        mj.mj_forward(self.model,self.d)
        self.xyz=self.d.site('gripperframe').xpos.copy()*1000
        a,b,z=self.xyz
        require(self.d.ncon==0 and 150<a<420 and -250<b<250 and 25<z<320,'measured pose '+str(self.xyz))
        if b<47 and a>198: require(z>=119,'basket clearance')
        if self.verify_held: self.monitor()
    def monitor(self):
        t,frame=self.pair.latest['wrist']
        if self.seen==t: return
        self.seen=t
        sm=cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)
        hsv=cv2.cvtColor(sm[110:158,117:186],cv2.COLOR_BGR2HSV)
        ribbon=float(np.mean(cv2.inRange(hsv,(5,57,60),(36,245,255))>0))
        if self.template is None:
            self.template=gray[97:154,103:195].copy()
        _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(gray[72:179,78:220],self.template,cv2.TM_CCOEFF_NORMED))
        shift=float(np.linalg.norm(np.array(loc)-25))
        bad=(ribbon<.015 or score<.64 or shift>18)
        self.bad=self.bad+1 if bad else 0
        print(json.dumps(dict(t=t,ribbon=ribbon,match=score,shift=shift,bad=self.bad)),file=self.vision)
        require(self.bad<2,'visual grip uncertain')
    def move(self,name,q):
        self.label=name
        if self.tag=='ease':
            delta=counts(q)-self.goal
            require(np.all(delta[[0,2,3,4,5]]==0) and 0<delta[1]<=13,'shoulder relief only')
        for b in line(self.goal,counts(q)):
            interval=max(self.min_period,.034 if self.xyz[2]<65 else .026)
            while self.latest_write and CLOCK()-self.latest_write<interval-.002:
                time.sleep(min(.012,max(0,self.latest_write+interval-CLOCK())))
                if CLOCK()-self.latest_write<interval-.003: self.read(True)
            if self.latest_write: time.sleep(max(0,self.latest_write+interval-CLOCK()))
            x=self.read(True)
            if any(max(map(abs,v['speed']))>=150 for v in self.window[-2:]):
                x=self.dwell(.18)
                require(max(map(abs,x['speed']))<100,'speed not settling')
            if self.tag in {'close','pinch'} and (x['pos'][5]-b[5]>27 or abs(x['load'][5])>=116):
                print('Contact, hold',x['pos'],x['load'],flush=True)
                break
            if self.tag in {'proof','lift','cross','lower'} and x['pos'][1]-b[1]>67:
                x=self.dwell(.4)
                require(x['pos'][1]-b[1]<=67,'shoulder not following')
            if self.tag=='ease':
                require(x['pos'][1]>=b[1]+20 and 0<=x['load'][1]<=200,'unloading')
            self.send(b)
        x=self.dwell(.65)
        print(name,x['pos'],x['load'],'mm',self.xyz.round(2),'peak',self.peak.round(3),flush=True)
        self.pair.snap(name)
        self.window=[]
        return x

def stage(stage,ref,live):
    require(ref.is_dir() and ref.parent in {OUT,SESSION},'reference directory')
    last=json.loads((ref/'result.json').read_text())['last']
    before,measured=map(np.array,[last['goal'],last['pos']])
    check_counts(before)
    require(last['torque']==[1]*6,'initial hold')
    moves=STAGES[stage]
    plan=inspect(moves,before)
    print(plan,flush=True)
    if not live: return
    require(not (SESSION/'STOP').exists() and not (ROOT/'runs'/'STOP').exists(),'halt')
    dest=SESSION/time.strftime('%H%M%S_'+stage)
    with Pair(dest) as pair:
        (dest/'plan.json').write_text(json.dumps(dict(reference=ref.name,init=last,stage=stage,plan=plan),indent=2))
        scene_check(pair,ref)
        with serial.Serial('COM17',1000000,timeout=.04,write_timeout=.04) as bus,(dest/'feedback.jsonl').open('x') as log:
            run=Guided(bus,pair,log)
            result={'completed':False}
            try:
                run.start(before,measured,stage)
                for name,q in moves:
                    run.move(name,q)
                result['completed']=True
            except BaseException as e:
                result['error']=repr(e)
                print('STOP',repr(e),flush=True)
                raise
            finally:
                result.update(last=run.last,peak_speed_deg_s=run.peak.tolist(),commands=run.sent)
                (dest/'result.json').write_text(json.dumps(result,indent=2))
                if hasattr(run,'vision'): run.vision.close()
                print('commands',run.sent,'peak',run.peak.round(3),flush=True)
                time.sleep(.5)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    p.add_argument('reference')
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    ref=OUT/a.reference if a.reference=='175157_approach' else SESSION/a.reference
    stage(a.stage,ref.resolve(),a.live)
