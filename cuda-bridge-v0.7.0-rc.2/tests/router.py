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
bf='_ZN6strata7kernels47_GLOBAL__N__a0fe9e85_14_native_bf16_cu_c122162e'
top='_ZN6strata7kernels48_GLOBAL__N__95207ea6_15_router_top10_cu_731ba723'
native='_ZN6strata7kernels49_GLOBAL__N__9811e63f_16_native_router_cu_9ae99bdc'
symbols=[bf+'20bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfii',bf+'26bf16_f32_mmvf_multi_kernelILi256ELi4ELb1ELb0EEEvPKfxPKtPfxiii',
         top+'19router_top10_kernelEPKfiiiPiPf',native+'17route_topk_logitsILi256ELi8EEEvPKfPiPfi']
symbols=[x.encode() for x in symbols]
if '--abi' in sys.argv:
    with open(sys.argv[sys.argv.index('--abi')+1],'rb') as f:entries={l.split()[0] for l in f if l.strip()}
    assert all(n in entries for n in symbols)
for i,n in enumerate(symbols):rt.__cudaRegisterFunction(h,ptr(i+1),n,n,-1,None,None,None,None,None)
rt.__cudaRegisterFatBinaryEnd(h)
rng=np.random.default_rng(29)
s=ptr()
call(rt.cudaStreamCreate,ref(s))
allocated=[]
def put(a):
    p=ptr()
    call(rt.cudaMalloc,ref(p),c.c_size_t(a.nbytes))
    call(rt.cudaMemcpy,p,ptr(a.ctypes.data),c.c_size_t(a.nbytes),1)
    allocated.append(p)
    return p
def get(a,p):
    call(rt.cudaMemcpy,ptr(a.ctypes.data),p,c.c_size_t(a.nbytes),2)
    return a
def run(k,args,g):
    a=(ptr*len(args))(*(c.addressof(x) for x in args))
    call(rt.cudaLaunchKernel,ptr(k),D(g,1,1),D(256,1,1),a,c.c_size_t(0),s)
if '--model' in sys.argv:
    with open(sys.argv[sys.argv.index('--model')+1],'rb') as f:
        shape,t,off=directory(f)['blk.0.ffn_gate_inp.weight']
        assert shape==(2048,256) and t==0
        f.seek(off)
        w=np.fromfile(f,dtype='f4',count=2048*256).reshape(256,2048)
else:w=rng.standard_normal((256,2048),dtype='f4')*.015
bf16=(w.view('u4')>>16).astype('u2')
w=(bf16.astype('u4')<<16).view('f4')
W=put(bf16)
ci=c.c_int
for n in [1,4]:
    x=rng.standard_normal((n,2056),dtype='f4')
    if n>1:x[-1]=0
    y=np.full((n,256),np.nan,'f4')
    ids=np.full((n,8),-1,'i4')
    weights=np.full((n,8),np.nan,'f4')
    X,Y,I,P=map(put,[x,y,ids,weights])
    graph,exe=ptr(),ptr()
    call(rt.cudaStreamBeginCapture,s,0)
    if n==1:
        run(1,[X,W,Y,ci(2048),ci(1)],256)
        run(3,[Y,ci(n),ci(256),ci(8),I,P],n)
    else:
        run(2,[X,c.c_int64(2056),W,Y,c.c_int64(256),ci(2048),ci(n),ci(0)],256)
        run(4,[Y,I,P,ci(n)],n)
    call(rt.cudaStreamEndCapture,s,ref(graph))
    call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
    call(rt.cudaGraphLaunch,exe,s)
    call(rt.cudaStreamSynchronize,s)
    expected=x[:,:2048].astype('f8')@w.T.astype('f8')
    np.testing.assert_allclose(get(y,Y),expected,atol=1e-5,rtol=1e-5)
    inds=np.argsort(-expected,axis=1,kind='stable')[:,:8]
    ex=np.exp(np.take_along_axis(expected,inds,axis=1)-expected.max(axis=1,keepdims=True))
    np.testing.assert_array_equal(get(ids,I),inds)
    np.testing.assert_allclose(get(weights,P),ex/ex.sum(axis=1,keepdims=True),atol=3e-6)
    call(rt.cudaGraphExecDestroy,exe)
    call(rt.cudaGraphDestroy,graph)
    print(json.dumps(dict(tokens=n,model='--model' in sys.argv,ids_exact=True,max_abs=float(np.max(np.abs(y-expected))))),flush=True)
for p in allocated:call(rt.cudaFree,p)
call(rt.cudaStreamDestroy,s)
rt.__cudaUnregisterFatBinary(h)
