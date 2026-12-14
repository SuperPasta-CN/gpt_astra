"""Camera-only process. Never opens the servo bus."""
import os, time, json, shutil, cv2
from capture_pair import Pair, OUT, CLOCK
BASE = OUT/'sheep_astra_v1'/'runs'

def replace_file(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_bytes(data)
    for k in range(20):
        try:
            os.replace(tmp,path)
            return True
        except PermissionError:
            time.sleep(.003)
    return False

def record():
    dest=BASE/time.strftime('%Y%m%d_%H%M%S')
    print(dest,flush=True)
    with Pair(dest) as pair:
        latest={}
        previous={}
        k=0
        while not (dest/'FINISH').exists() and CLOCK()-pair.start<3600:
            if pair.errors: raise IOError(pair.errors)
            # No servo control in this process. Keep original capture timestamps
            # across USB stalls. The separate motion process refuses old frames.
            if max(CLOCK()-t for t,_ in pair.latest.values())>6: raise IOError('camera timeout')
            changed=False
            for n,(t,frame) in pair.latest.copy().items():
                if previous.get(n)==t: continue
                if n in previous and t-previous[n]>.25:
                    with (dest/'gaps.jsonl').open('a') as f:
                        print(json.dumps(dict(camera=n,video_s=t-pair.start,interval=t-previous[n])),file=f)
                previous[n]=t
                path=dest/(n+'_live'+str(k%32)+'.jpg')
                ok,data=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,96])
                if not ok: raise IOError(n)
                if not replace_file(path,data): continue
                latest[n]=(t,path.name)
                changed=True
            if changed:
                if len(latest)==2:
                    with (dest/'frames.jsonl').open('ab') as stream:
                        stream.write(json.dumps(dict(start=pair.start,frames=latest)).encode()+b'\n')
                k+=1
            if k%50==0 and shutil.disk_usage(dest).free<3e9: raise IOError('disk full')
            time.sleep(.013)
        (dest/'STOP').touch()
if __name__=='__main__':
    record()
