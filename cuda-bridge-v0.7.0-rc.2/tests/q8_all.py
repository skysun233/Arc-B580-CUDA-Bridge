"""Check all eligible dense trunk matrices and the output head against the prior kernels."""
from q4rt import c,ptr,call,rt,s,register,close,alloc,D,read,np,json,write,dev
from gguf_rows import directory
from pathlib import Path
import sys,os,hashlib
out=Path(__file__).resolve().parents[1]/'results'
out.mkdir(exist_ok=True)
tag=sys.argv[1]
rng=np.random.default_rng(1304)
base='_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c24native_'
names=['small_mmvq_kernelINS1_8Q80BlockELi8ELb0EEEvPKT_PKNS1_8Q81BlockEPfii']
names.extend(f'mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi{n}ELi4ELi1ELb0ELb0EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiS9_SD_' for n in range(2,5))
symbols=[(base+name).encode() for name in names]
register(symbols)
records={}
total=0
with open(sys.argv[2],'rb') as f:
    matrices=directory(f)
    for name,(shape,kind,offset) in matrices.items():
        if kind!=8 or len(shape)!=2 or not (name.startswith('blk.') or name=='output.weight'):continue
        k,m=shape
        if k%128 or m%32:continue
        b=k//32
        a=rng.integers(-127,128,(4,b,36),dtype='i1')
        a[:,:,:2]=rng.uniform(.00001,.02,(4,b,1)).astype('f2').view('i1')
        a[:,:,2:4]=0
        x=alloc(a)
        ys=[hashlib.sha256() for _ in range(4)]
        f.seek(offset)
        for pos in range(0,m,8192):
            rows=min(8192,m-pos)
            w=np.fromfile(f,dtype='i1',count=rows*b*34)
            assert w.size==rows*b*34
            W=alloc(w)
            y=np.full(rows*4+16,-123456,'f4')
            Y=alloc(y)
            for n in range(1,5):
                write(Y,y)
                args=[W,x,Y,c.c_int(k),c.c_int(rows)]
                if n>1:args.extend([ptr(),ptr()])
                argv=(ptr*len(args))(*(c.addressof(v) for v in args))
                call(rt.cudaLaunchKernel,ptr(n),D(rows,1,1),D(32,4,1),argv,c.c_size_t(0),s)
                call(rt.cudaStreamSynchronize,s)
                values=read(Y,y)
                assert np.all(values[rows*n:]==-123456) and np.all(np.isfinite(values)) and np.all(values[:rows*n]!=-123456)
                ys[n-1].update(values[:rows*n].tobytes())
                total+=rows*n*4
            for _ in range(2):call(rt.cudaFree,dev.pop())
        call(rt.cudaFree,dev.pop())
        records[name]=[h.hexdigest() for h in ys]
        if len(records)%100==0:print(tag,len(records),'matrices',flush=True)
close()
assert len(records)>200 and 'output.weight' in records
(out/(tag+'-dense.json')).write_text(json.dumps(records,indent=1))
if tag!='standard':
    reference=json.loads((out/'standard-dense.json').read_bytes())
    assert records==reference,[k for k in records if records[k]!=reference[k]][:10]
print(tag,len(records),'matrices',4*len(records),'digests',total,'checked bytes',flush=True)
