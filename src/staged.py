"""Single bounded stage. No serial connection unless explicitly selected.
Record on both cameras before limit readback, torque or position writes.
A STOP file under gpt_astra/runs halts subsequent steps. Not a physical E-stop.
"""
import argparse, json, time, serial, cv2, numpy as np
from capture_pair import Pair, OUT, CLOCK
from route import POSES, initial, counts, inspect, line, degrees, check_counts, require, RAD
from feedback import tx, verify_config, sample, validate

PERIOD=0.052
SPEED=50
ACC=2

def sync(s,addr,values,width):
    require((addr,width) in [(46,2),(41,1),(42,2)] and len(values)==6,'address')
    payload=[addr,width]
    for i,a in enumerate(values):
        payload.extend([i+1,*int(a).to_bytes(width,'little')])
    tx(s,254,131,payload)

def caps(x):
    require(x['limit']==[SPEED]*6 and x['acc']==[ACC]*6,'speed/acceleration readback failed')

def idle(x):
    require(not any(x['speed']+x['moving']),'not stationary')

class Runner:
    edge_ref=OUT/'camera_test_174719'/'top_end.png'
    max_speed=100
    min_period=PERIOD
    def __init__(self,s,pair,log):
        self.s,self.pair,self.log=s,pair,log
        self.last=None
        self.window=[]
        self.active=False
        self.peak=np.zeros(6)
        self.sent=0
        self.goal=None
        self.label='before'
        self.latest_write=0
        self.tag=''
        self.frame_id=None
        self.border=None
        self.prev_top=None
        if hasattr(pair,'latest'):
            ref=cv2.imread(str(self.edge_ref),0)
            require(ref is not None,'missing workspace reference')
            self.border=cv2.resize(ref,(320,180),interpolation=cv2.INTER_AREA)
            self.check_border()

    def check_border(self):
        if self.border is None: return
        stamp,frame=self.pair.latest['top']
        if stamp==self.frame_id: return
        self.frame_id=stamp
        small=cv2.cvtColor(cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        diff=cv2.absdiff(small,self.border)>40
        require(diff[:12,:].mean()<.055 and diff[:110,:40].mean()<.07 and diff[:98,-32:].mean()<.07,'workspace edge changed')
        if self.prev_top is not None:
            require(np.mean(cv2.absdiff(small,self.prev_top)>45)<.035,'sudden motion in scene')
        self.prev_top=small

    def read(self,active=False,check_temp=True):
        self.pair.check()
        self.check_border()
        x=sample(self.s)
        x['stage']=self.label
        x['video_ms']=round((x['t']-self.pair.start)*1000)
        print(json.dumps(x,separators=(',',':')),file=self.log,flush=True)
        self.peak=np.maximum(self.peak,np.abs(x['speed'])*RAD)
        self.last=x
        if check_temp and 52<=max(x['temperature'])<60:
            # Stop dispatch, check all other guards and require fresh consecutive
            # readings safely below threshold. Never suppress any speed or load fault.
            validate(x,verify_temp=False,max_speed=self.max_speed)
            affected=[i for i,t in enumerate(x['temperature']) if t>=52]
            for _ in range(3):
                time.sleep(.004)
                v=self.read(active,False)
                # read(...,False) still validates <52 for all six.
                require(all(v['temperature'][i]<47 for i in affected),'temperature confirmation')
            return v
        validate(x,max_speed=self.max_speed)
        if active:
            caps(x)
            require(x['torque']==[1]*6,'torque lost')
            require(x['goal']==list(self.goal),'goal readback')
            self.tracking(x)
            if self.window:
                require(x['t']-self.window[-1]['t']<.09,'feedback gap')
            for prev in reversed(self.window):
                dt=x['t']-prev['t']
                if dt>=.060:
                    travel=np.abs(np.array(x['pos'])-prev['pos'])*RAD
                    require(max(travel)/dt<=9.5,'position speed guard '+str(travel/dt))
                    break
            self.window=(self.window+[x])[-7:]
        return x

    def tracking(self,x):
        delta=np.array(x['pos'])-self.goal
        if self.tag=='approach':
            require(delta[2]<=42,'elbow sag')
            delta[2]-=min(28,max(0,int(self.goal[1])-1335))
        err=np.abs(delta)
        require(max(err[:5])<=22 and err[5]<=34,'tracking '+str(err))

    def send(self,b):
        check_counts(b)
        if self.goal is not None:
            require(np.max(np.abs(self.goal-b))<=1,'step')
            require(CLOCK()-self.latest_write>=self.min_period-.0001,'command rate')
        else:
            require(self.last['pos']==list(b),'starting target')
        self.pair.check()
        require(CLOCK()-self.last['t']<.03,'stale feedback')
        sync(self.s,42,b,2)
        self.latest_write=CLOCK()
        self.goal=b.copy()
        self.active=True
        self.sent+=1

    def dwell(self,delay):
        end=CLOCK()+delay
        time.sleep(.004)
        while True:
            x=self.read(True)
            if CLOCK()>=end: return x
            time.sleep(.018)

    def prepare(self,name):
        self.tag=name
        conf=verify_config(self.s)
        (self.pair.dest/'settings.json').write_text(json.dumps(conf))
        expected=initial(name)
        x=self.read()
        idle(x)
        if name=='test' and x['torque']==[0]*6:
            require(x['torque']==[0]*6 and np.max(abs(expected-x['pos']))<=2,'different start')
            sync(self.s,46,[SPEED]*6,2)
            v=self.read()
            require(v['limit']==[SPEED]*6 and v['torque']==[0]*6,'speed not set')
            sync(self.s,41,[ACC]*6,1)
            for _ in range(4):
                v=self.read()
                caps(v)
                idle(v)
                require(v['torque']==[0]*6 and v['pos']==x['pos'],'changed while setting speed')
                time.sleep(.005)
            self.label='align'
            v=self.read()
            caps(v)
            idle(v)
            require(v['torque']==[0]*6 and v['pos']==x['pos'],'changed')
            self.send(np.array(v['pos']))
            self.dwell(.85)
        else:
            caps(x)
            require(x['torque']==[1]*6,'not holding')
            require(x['goal']==list(expected),'wrong previous stage')
            self.goal=expected.copy()
            self.active=True
            self.dwell(.85 if name=='test' else .35)
        print('Start',self.goal,'limits',self.last['limit'],'torque',self.last['torque'],flush=True)

    def move(self,name,q):
        self.label=name
        for b in line(self.goal,counts(q)):
            if self.latest_write:
                time.sleep(.012)
                self.read(True)
                time.sleep(.013)
                self.read(True)
            wait=self.latest_write+PERIOD-CLOCK()
            if wait>0: time.sleep(wait)
            x=self.read(True)
            if any(max(map(abs,v['speed']))>=100 for v in self.window[-3:]):
                x=self.dwell(.15)
                require(max(map(abs,x['speed']))<100,'velocity not settling')
            if self.tag=='approach' and x['pos'][2]-b[2]>42:
                x=self.dwell(.35)
                require(x['pos'][2]-b[2]<=42,'waiting on elbow')
            self.send(b)
        x=self.dwell(.65)
        print(name,x['pos'],x['load'],'peak deg/s',self.peak.round(3),flush=True)
        self.pair.snap(name)
        self.window=[]
        return x

def scene_check(pair,ref):
    pair.check()
    for n in ('top','wrist'):
        img=cv2.imread(str(ref/(n+'_end.png')),0)
        cur=cv2.cvtColor(pair.latest[n][1],cv2.COLOR_BGR2GRAY)
        require(img is not None and cur.shape==img.shape,'missing reference')
        diff=cv2.absdiff(cv2.GaussianBlur(img,(9,9),0),cv2.GaussianBlur(cur,(9,9),0))
        print('scene check',n,float(np.mean(diff>35)),flush=True)
        require(np.mean(diff>35)<.018,'scene changed '+n)
    pair.check()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=POSES)
    parser.add_argument('--reference')
    parser.add_argument('--live',action='store_true')
    opt=parser.parse_args()
    route=POSES[opt.stage]
    plan=inspect(route,initial(opt.stage))
    print(json.dumps(plan),flush=True)
    if not opt.live: return
    require(opt.reference and (OUT/opt.reference).resolve().parent==OUT.resolve(),'local reference')
    require(opt.stage in {'test','approach','reach'},'requires review of current grasp images and contact feedback')
    dest=OUT/time.strftime('%H%M%S_'+opt.stage)
    with Pair(dest) as pair:
        (dest/'plan.json').write_text(json.dumps(plan,indent=2))
        scene_check(pair,OUT/opt.reference)
        with serial.Serial('COM17',1000000,timeout=.040,write_timeout=.040) as s, (dest/'feedback.jsonl').open('x') as log:
            run=Runner(s,pair,log)
            result={'completed':False}
            try:
                run.prepare(opt.stage)
                for name,q in route: run.move(name,q)
                result['completed']=True
            except BaseException as e:
                # No command queue, each goal is just one tick beyond its predecessor.
                # Freeze dispatch. Never chase the encoder, re-enable torque or open the jaw on errors.
                result['error']=repr(e)
                print('STOP',repr(e),flush=True)
                raise
            finally:
                result.update(last=run.last,peak_speed_deg_s=run.peak.tolist(),commands=run.sent)
                (dest/'result.json').write_text(json.dumps(result,indent=2))
                print('commands',run.sent,'peak feedback deg/s',run.peak.round(3),flush=True)
                time.sleep(.5)

if __name__=='__main__': main()
