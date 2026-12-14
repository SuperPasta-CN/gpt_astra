"""Read STS position, speed, torque/load, status and configuration on COM17."""
import time, json, serial, numpy as np
from route import lo, hi, cal, check_counts, require, RAD

def tx(s,i,op,params):
    pkt=bytes([i,len(params)+2,op])+bytes(params)
    msg=b'\xff\xff'+pkt+bytes([~sum(pkt)&255])
    if s.write(msg)!=len(msg): raise RuntimeError('tx error')
def group(s,addr,n):
    tx(s,254,130,[addr,n,1,2,3,4,5,6])
    buf=s.read(6*(6+n))
    rv=[]
    for i in range(6):
        raw=buf[i*(6+n):(i+1)*(6+n)]
        if len(raw)!=6+n or raw[:5]!=bytes([255,255,i+1,n+2,0]) or sum(raw[2:])%256!=255:
            raise RuntimeError(('reply',i+1,len(buf),raw.hex()))
        rv.append(raw[5:-1])
    return rv

def word(a,j):
    return a[j]+256*a[j+1]
def signed(x,bit):
    return -(x-(1<<bit)) if x&(1<<bit) else x

def verify_config(s):
    settings=group(s,0,40)
    limits=group(s,80,7)
    for j,a in enumerate(settings):
        require(word(a,3)==777 and a[5]==j+1 and a[33]==0,'model, id or mode')
        require(a[18]==12 and a[30]==1 and limits[j][1:4]==bytes([20,50,1]),'speed scale')
        require(word(a,9)==lo[j] and word(a,11)==hi[j] and signed(word(a,31),11)==cal[j]['homing_offset'],'calibration mismatch')
    return {'config':[list(x) for x in settings],'limits':[list(x) for x in limits]}

def sample(s):
    t=time.perf_counter()
    buf=group(s,40,31)
    end=time.perf_counter()
    out={'t':(t+end)/2,'dt':end-t,'wall_s':time.time()}
    for name,k in [('pos',16),('speed',18),('load',20),('goal',2),('limit',6),('current',29),('torque_limit',8)]:
        out[name]=[word(a,k) for a in buf]
    for name,k in [('torque',0),('acc',1),('V10',22),('temperature',23),('pending',24),('status',25),('moving',26)]:
        out[name]=[a[k] for a in buf]
    for name,bit in [('speed',15),('load',10),('current',15)]:
        out[name]=[signed(x,bit) for x in out[name]]
    return out

def validate(x,verify_temp=True,max_speed=100):
    check_counts(np.array(x['pos']))
    require(x['dt']<0.04 and not any(x['status']+x['pending']),'late or faulted')
    require(min(x['V10'])>=105 and max(x['V10'])<=132 and (not verify_temp or max(x['temperature'])<52),'voltage or temperature')
    require(all(0<a<=b for a,b in zip(x['torque_limit'],[1000]*5+[500])),'torque limits')
    require(0<max_speed<=150 and max(map(abs,x['speed']))<=max_speed,'velocity feedback at stop threshold '+str(x['speed']))
    require(max(map(abs,x['load'][:5]))<460 and abs(x['load'][5])<220,'high load')
    require(max(map(abs,x['current']))<170,'current')

if __name__=='__main__':
    with serial.Serial('COM17',1000000,timeout=.04,write_timeout=.04) as s:
        verify_config(s)
        for i in range(12):
            x=sample(s)
            validate(x)
            time.sleep(.024)
        print(x)
