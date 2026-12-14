"""Write two timestamped H.264 videos on a common host clock, without robot control."""
import time, json, threading, shutil
from pathlib import Path
from fractions import Fraction
import cv2, av

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs' / 'sheep_20261212_1730'
CLOCK = time.perf_counter


class Pair:
    def __init__(self, dest):
        self.dest = Path(dest)
        self.stop = threading.Event()
        self.go = threading.Event()
        self.threads, self.ready, self.latest, self.errors = [], set(), {}, []
        self.info = {}

    def worker(self, name, idx):
        cap = vid = None
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                raise RuntimeError('cannot open index '+str(idx))
            for k,v in [(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')),(3,1280),(4,720),(5,30)]:
                cap.set(k,v)
            vid = av.open(str(self.dest / (name+'.mp4')), 'w', options={'movflags':'frag_keyframe+empty_moov+default_base_moof'})
            stream = vid.add_stream('libx264',rate=10)
            stream.width, stream.height, stream.pix_fmt = 1280,720,'yuv420p'
            stream.options = {'crf':'17','preset':'ultrafast','tune':'zerolatency','g':'10'}
            stream.codec_context.time_base = Fraction(1,1000)
            n = warm = 0
            with open(self.dest/(name+'.csv'),'x',buffering=1) as log:
                print('frame,monotonic_s,wall_s,pts_ms',file=log)
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    now, wall = CLOCK(),time.time()
                    if not ok or frame.shape!=(720,1280,3):
                        raise RuntimeError('missing frame')
                    warm += 1
                    if warm>=10:
                        self.ready.add(name)
                    if not self.go.is_set() or now<self.start:
                        continue
                    t = round((now-self.start)*1000)
                    if not n:
                        first=t
                        if not cv2.imwrite(str(self.dest / (name+'_start.png')),frame):
                            raise RuntimeError('snapshot')
                    f = av.VideoFrame.from_ndarray(frame, format='bgr24')
                    f.time_base = Fraction(1,1000)
                    f.pts = t
                    for pkt in stream.encode(f):
                        vid.mux(pkt)
                    print(n,now,wall,t,sep=',',file=log)
                    n+=1
                    self.latest[name] = (now,frame)
                    self.info[name]={'index':idx,'frames':n,'first_ms':first,'last_ms':t}
            for pkt in stream.encode(None):
                vid.mux(pkt)
            if n:
                cv2.imwrite(str(self.dest/(name+'_end.png')),self.latest[name][1])
        except BaseException as e:
            self.errors.append(name+': '+repr(e))
        finally:
            if cap is not None:
                cap.release()
            if vid is not None:
                try:
                    vid.close()
                except Exception as e:
                    self.errors.append(repr(e))

    def check(self):
        if self.errors:
            raise RuntimeError(self.errors)
        if len(self.latest)!=2 or max(CLOCK()-t for t,_ in self.latest.values())>0.4:
            raise RuntimeError('camera stale')
        if (self.dest/'STOP').exists() or (self.dest.parent/'STOP').exists() or (ROOT/'runs'/'STOP').exists():
            raise RuntimeError('STOP')

    def snap(self,label):
        self.check()
        for name,(t,frame) in self.latest.copy().items():
            if not cv2.imwrite(str(self.dest / (name+'_'+label+'.png')),frame):
                raise RuntimeError('snapshot failed')

    def __enter__(self):
        self.dest.mkdir(parents=True,exist_ok=False)
        if shutil.disk_usage(self.dest).free<3e9:
            raise RuntimeError('disk space')
        try:
            for i,name in enumerate(('top','wrist')):
                th=threading.Thread(target=self.worker,args=(name,i),daemon=True)
                self.threads.append(th)
                th.start()
                deadline=CLOCK()+23
                while name not in self.ready:
                    if self.errors or CLOCK()>deadline:
                        raise RuntimeError(self.errors or 'camera timeout')
                    time.sleep(.03)
            self.start=CLOCK()+.05
            self.go.set()
            time.sleep(1.4)
            self.check()
            if min(x['frames'] for x in self.info.values())<7:
                raise RuntimeError('low camera frame rate')
            print('Recording',self.dest,self.info,flush=True)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stop.set()
        for th in self.threads:
            th.join(4)
            if th.is_alive():
                self.errors.append('camera thread timeout')
        report={'start_monotonic':getattr(self,'start',None),'cameras':self.info,'errors':self.errors}
        (self.dest/'capture.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)

    def __exit__(self,typ,val,tb):
        self.close()
        if self.errors and not typ:
            raise RuntimeError(self.errors)


if __name__=='__main__':
    with Pair(OUT / time.strftime('camera_test_%H%M%S')) as pair:
        time.sleep(2.5)
        pair.check()
