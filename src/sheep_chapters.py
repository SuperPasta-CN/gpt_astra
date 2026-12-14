"""Add navigation points to the local composite. Source recordings are read-only."""
import struct, os, io
from sheep_split import av,BASE,SOURCES

MOVIE=BASE/'sheep_dual_sync.mp4'
MARKS=[
 (0,'双摄准备'),
 (134229,'接近小羊与初次试抓'),
 (632578,'调整抓取角度'),
 (1253100,'尝试抓取前蹄'),
 (1972591,'调整到下颌位置'),
 (2459800,'夹住小羊'),
 (2519000,'提起小羊'),
 (3274593,'准备搬运'),
 (3576000,'抬高前臂'),
 (3649600,'移向篮沿'),
 (4173000,'越过篮沿'),
 (4357000,'对准篮口'),
 (4390200,'松爪放入篮子'),
 (4427328,'回折准备'),
 (4534400,'收回机械臂'),
 (4966000,'调整腕部镜头'),
 (4989800,'篮中小羊特写'),
]

def atoms(fp,offset,end):
    while offset<end:
        fp.seek(offset)
        size,tag=struct.unpack('>I4s',fp.read(8))
        if size==1:size=struct.unpack('>Q',fp.read(8))[0]
        assert size>=8 and offset+size<=end
        yield offset,size,tag
        offset+=size
    assert offset==end

def box(tag,data):
    return struct.pack('>I4s',len(data)+8,tag)+data

def build(moov,marks):
    chapter=struct.pack('>IIB',1<<24,0,len(marks))
    for ms,title in marks:
        label=title.encode('utf-8')
        chapter+=struct.pack('>QB',ms*10000,len(label))+label
    children=[]
    found=False
    for p,s,k in atoms(io.BytesIO(moov),8,len(moov)):
        if k==b'udta':
            assert not found and b'chpl' not in moov[p:p+s]
            children.append(box(k,moov[p+8:p+s]+box(b'chpl',chapter)))
            found=True
        else:children.append(moov[p:p+s])
    if not found:children.append(box(b'udta',box(b'chpl',chapter)))
    return box(b'moov',b''.join(children))

def append_index(fp,marks):
    # Keep the original index intact as a free box, avoiding a multi-GB
    # copy or any change to media offsets. Flush the replacement first.
    end=fp.seek(0,2)
    entries=list(atoms(fp,0,end))
    print('MP4 boxes',entries)
    (p,s,k),=[e for e in entries if e[2]==b'moov']
    assert s<64*1024**2 and any(e[2]==b'mdat' for e in entries)
    fp.seek(p)
    old=fp.read(s)
    updated=build(old,marks)
    def sync():
        fp.flush()
        if not isinstance(fp,io.BytesIO):os.fsync(fp.fileno())
    try:
        fp.seek(end);fp.write(updated);sync()
        fp.seek(end);assert fp.read()==updated
        fp.seek(p+4);fp.write(b'free');sync()
        fp.seek(0)
        with av.open(fp,format='mp4') as c:
            v=c.streams.video[0]
            assert c.duration>marks[-1][0]*1000
            for ms,_ in marks:
                c.seek(int(ms/1000/v.time_base),stream=v)
                frame=next(c.decode(v))
                assert abs(frame.time-ms/1000)<4
            av.logging.set_level(av.logging.INFO)
            info=c.dumps_format()
            if 'Chapter' in info:
                print(info[:550])
                assert all(t in info for _,t in marks)
    except BaseException:
        fp.seek(p+4);fp.write(b'moov');fp.truncate(end);sync()
        raise
    print('Validated',len(marks),'chapter seeks')

if __name__=='__main__':
    import sys
    if '--write' in sys.argv:
        with MOVIE.open('r+b') as fp:append_index(fp,MARKS)
    else:
        sample=io.BytesIO((SOURCES/'20261213_001206'/'wrist_5s.mp4').read_bytes())
        append_index(sample,[(0,'测试画面'),(2400,'时间同步')])
