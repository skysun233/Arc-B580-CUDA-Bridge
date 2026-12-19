"""Read-only GGUF v3 directory and raw Q8_0 blocks. No dependency on llama.cpp."""
from struct import unpack

def directory(file):
    def read(n):
        data=file.read(n)
        if len(data)!=n:raise EOFError('truncated GGUF')
        return data
    def u32():return unpack('<I',read(4))[0]
    def u64():return unpack('<Q',read(8))[0]
    def name():
        n=u64()
        if n>65536:raise ValueError('invalid name width')
        return read(n).decode()
    def skip(t,n=1):
        if t==8:
            for _ in range(n):file.seek(u64(),1)
        elif t==9:
            for _ in range(n):skip(u32(),u64())
        else:file.seek([1,1,2,2,4,4,4,1,0,0,8,8,8][t]*n,1)
    if read(4)!=b'GGUF' or u32()!=3:raise ValueError('expected GGUF v3')
    nt,nk=u64(),u64()
    align=32
    for _ in range(nk):
        key,t=name(),u32()
        if key=='general.alignment' and t==4:align=u32()
        else:skip(t)
    entries={}
    for _ in range(nt):
        key=name()
        dims=tuple(u64() for _ in range(u32()))
        entries[key]=(dims,u32(),u64())
    base=(file.tell()+align-1)//align*align
    return {k:(shape,t,base+offset) for k,(shape,t,offset) in entries.items()}

if __name__=='__main__':
    import sys
    with open(sys.argv[1],'rb') as f:
        for key,(shape,t,offset) in directory(f).items():
            if key.startswith('blk.0.') or key=='output.weight':print(key,shape,t,offset)
