"""Q8_0 x Q8_1 ABI, graph replay and numerical checks. Optionally pass --model FILE.gguf."""
from ptx import c,ptr,ref,call,out,json,ptx
from gguf_rows import directory
import numpy as np
import sys
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class D(c.Structure):
    _fields_=[(k,c.c_uint) for k in 'xyz']
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
h=ptr(rt.__cudaRegisterFatBinary(ptx))
prefix='_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c24native_'
specs={}
def register(name,spec):
    key=ptr(len(specs)+1)
    full=(prefix+name).encode()
    specs[spec]=(key,full)
    rt.__cudaRegisterFunction(h,key,full,full,-1,None,None,None,None,None)
for small in range(2):
    register(f'small_mmvq_kernelINS1_8Q80BlockELi8ELb{small}EEEvPKT_PKNS1_8Q81BlockEPfii',(1,4,4 if small else 1,0,0))
for n in range(2,9):
    for w,r,ts,p in [(4,r,ts,p) for r,p in [(1,0),(1,1),(2,0)] for ts in range(2)]+([(2,2,0,0)] if n>=5 else []):
        register(f'mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi{n}ELi{w}ELi{r}ELb{ts}ELb{p}EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiS9_SD_',(n,w,r,ts,p))
rt.__cudaRegisterFatBinaryEnd(h)
if '--abi' in sys.argv:
    with open(sys.argv[sys.argv.index('--abi')+1],'rb') as f:entries={line.split()[0] for line in f if line.strip()}
    assert all(name in entries for key,name in specs.values())
s=ptr()
call(rt.cudaStreamCreate,ref(s))
rng=np.random.default_rng(1957)
def upload(p,a):call(rt.cudaMemcpy,p,ptr(a.ctypes.data),c.c_size_t(a.nbytes),1)
def alloc(a):
    p=ptr()
    call(rt.cudaMalloc,ref(p),c.c_size_t(a.nbytes))
    upload(p,a)
    return p
def random_blocks(count,b,weight=False):
    q=rng.integers(-128,128,size=(count,b,32),dtype='i1')
    d=rng.uniform(-.012,.019,(count,b,1)).astype('f2')
    if not weight:
        d=abs(d)
        d=np.concatenate([d,(d*q.sum(-1,keepdims=True)).astype('f2')],axis=-1)
    return np.concatenate([d.view('i1'),q],axis=-1)
def oracle(w,x):
    # Integer dot per 32, scales and sum in double precision. No GPU reduction code reused.
    wd=w[:,:,:2].copy().view('f2').reshape(w.shape[:2]).astype('f8')
    xd=x[:,:,:2].copy().view('f2').reshape(x.shape[:2]).astype('f8')
    v=np.empty((len(x),len(w)),'f8')
    for i in range(len(x)):
        dot=np.einsum('rbk,bk->rb',w[:,:,2:],x[i,:,4:],dtype='i4')
        v[i]=(dot*wd*xd[i]).sum(axis=1)
    return v
def run(spec,weights,repeat=1,negative=False):
    n,warps,rows,ts,pair=spec
    m,b,_=weights[0].shape
    floats=np.full((m*n+32,),-123456.0,'f4')
    W=[alloc(w) for w in weights]
    Y=[alloc(floats) for w in weights]
    x=random_blocks(n,b)
    X=alloc(x)
    ni=c.c_int(b*32)
    values=[W[0],X,Y[0],ni,c.c_int(m)]
    if n!=1:values.extend([W[1] if pair else ptr(),Y[1] if pair else ptr()])
    args=(ptr*len(values))(*(c.addressof(a) for a in values))
    key=specs[spec][0]
    def launch():
        return rt.cudaLaunchKernel(key,D((m+rows-1)//rows*(pair+1),1,1),D(32,warps,1),args,c.c_size_t(0),s)
    if negative:
        ni.value+=1
        assert launch()==1
        rt.cudaGetLastError()
        ni.value-=1
        if pair:
            old=Y[1].value
            Y[1].value=old+132
            assert launch()==1
            rt.cudaGetLastError()
            Y[1].value=old
            call(rt.cudaStreamSynchronize,s)
            first=np.empty_like(floats)
            call(rt.cudaMemcpy,ptr(first.ctypes.data),Y[0],c.c_size_t(first.nbytes),2)
            np.testing.assert_array_equal(first,floats)
    graph,exe=ptr(),ptr()
    if repeat>1:call(rt.cudaStreamBeginCapture,s,0)
    rc=launch()
    assert rc==0,(spec,rc)
    if repeat>1:
        call(rt.cudaStreamEndCapture,s,ref(graph))
        call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
    err=0
    for it in range(repeat):
        if it:
            x=random_blocks(n,b)
            upload(X,x)
        if repeat>1:call(rt.cudaGraphLaunch,exe,s)
        call(rt.cudaStreamSynchronize,s)
        for w,y in zip(weights,Y):
            got=np.empty_like(floats)
            call(rt.cudaMemcpy,ptr(got.ctypes.data),y,c.c_size_t(got.nbytes),2)
            np.testing.assert_array_equal(got[-32:],floats[-32:])
            res=got[:-32].reshape(n,m)
            refval=oracle(w,x)
            np.testing.assert_allclose(res,refval,rtol=2e-5,atol=6e-5)
            err=max(err,float(np.max(np.abs(res-refval))))
    if repeat>1:
        call(rt.cudaGraphExecDestroy,exe)
        call(rt.cudaGraphDestroy,graph)
    for a in W+Y+[X]:call(rt.cudaFree,a)
    return err
if '--model' not in sys.argv:
    errors=[]
    for i,spec in enumerate(specs):
        b=[1,17,32,64,129][i%5]
        weights=[random_blocks(13,b,True) for _ in range(1+spec[-1])]
        errors.append(run(spec,weights,2 if spec[0] in (1,4) else 1,i==0 or spec==(4,4,1,0,1)))
    print(json.dumps(dict(symbols=len(errors),guards=True,negative=3,max_abs=max(errors))))
else:
    with open(sys.argv[sys.argv.index('--model')+1],'rb') as f:
        tensors=directory(f)
        def read(key):
            (k,m),t,offset=tensors['blk.0.'+key+'.weight']
            assert t==8 and not k%32
            f.seek(offset)
            return np.fromfile(f,dtype='i1',count=m*k//32*34).reshape(m,k//32,34)
        for names,spec in [(['attn_qkv'],(1,4,1,0,0)),(['attn_qkv'],(4,4,2,0,0)),
                           (['ssm_alpha','ssm_beta'],(4,4,1,0,1)),(['ssm_out'],(8,2,2,0,0)),
                           (['ffn_gate_shexp','ffn_up_shexp'],(3,4,1,0,1)),(['ffn_down_shexp'],(1,4,4,0,0))]:
            weights=[read(n) for n in names]
            err=run(spec,weights,2)
            print(json.dumps(dict(weights=names,columns=spec[0],rows=len(weights[0]),replays=2,guards=True,max_abs=err)),flush=True)
call(rt.cudaStreamDestroy,s)
rt.__cudaUnregisterFatBinary(h)
