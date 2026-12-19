"""Test mapped expert delivery without waiting on stream completion, plus fused SwiGLU."""
from ptx import c,ptr,ref,call,out,json,ptx
import numpy as np,time
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class D(c.Structure):
    _fields_=[(k,c.c_uint) for k in 'xyz']
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
h=ptr(rt.__cudaRegisterFatBinary(ptx))
sh=b'_ZN6strata7kernels49_GLOBAL__N__d91fdb7e_16_shared_expert_cu_0708558f'
names=[b'_ZN6strata7kernels27doorbell_publish_res_kernelEPKfPKiS4_iiiPfPiPji',
       b'_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c34native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi',
       sh+b'30sigmoid_scale_rows_vec4_kernelEP6float4PKfi',
       b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b419wait_flag_ge_kernelEPVKjj',
       b'_ZN6strata7kernels23copy_from_mapped_kernelEP6float4PVKS1_x']
for i,n in enumerate(names):rt.__cudaRegisterFunction(h,ptr(i+1),n,n,-1,None,None,None,None,None)
rt.__cudaRegisterFatBinaryEnd(h)
s=ptr()
call(rt.cudaStreamCreate,ref(s))
dev,host=[],[]
def write(p,x):call(rt.cudaMemcpy,p,ptr(x.ctypes.data),c.c_size_t(x.nbytes),1)
def alloc(x,pinned=False):
    p=ptr()
    if pinned:
        call(rt.cudaHostAlloc,ref(p),c.c_size_t(x.nbytes),2)
        c.memmove(p,x.ctypes.data,x.nbytes)
        host.append(p)
    else:
        call(rt.cudaMalloc,ref(p),c.c_size_t(x.nbytes))
        write(p,x)
        dev.append(p)
    return p
def read(p,x):
    a=np.empty_like(x)
    call(rt.cudaMemcpy,ptr(a.ctypes.data),p,c.c_size_t(a.nbytes),2)
    return a
def launch(key,values,grid=(1,1)):
    arr=(ptr*len(values))(*(c.addressof(v) for v in values))
    call(rt.cudaLaunchKernel,ptr(key),D(*grid,1),D(1024 if key==1 else 256,1,1),arr,c.c_size_t(0),s)
rng=np.random.default_rng(31)
x=rng.standard_normal(8192,dtype='f4')
ids=np.arange(32,dtype='i4')
resident=np.arange(256,dtype='i4')
X,I,R=map(alloc,[x,ids,resident])
dest=alloc(x,True)
idst=alloc(ids,True)
seq=alloc(np.zeros(1,'u4'),True)
signal=c.c_uint32.from_address(seq.value)
graph,exe=ptr(),ptr()
ci=c.c_int
call(rt.cudaStreamBeginCapture,s,0)
launch(1,[X,I,R,ci(256),ci(x.size),ci(ids.size),dest,idst,seq,ci(1)])
call(rt.cudaStreamEndCapture,s,ref(graph))
call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
for rep in range(1,65):
    ids=rng.choice(256,32,replace=False).astype('i4')
    resident[:]=1
    if rep%2:resident[ids[-1]]=-1
    x=rng.standard_normal(8192,dtype='f4')
    for p,arr in ((I,ids),(R,resident),(X,x)):write(p,arr)
    c.memset(dest,0,x.nbytes)
    c.memset(idst,0,ids.nbytes)
    call(rt.cudaGraphLaunch,exe,s)
    stop=time.monotonic()+3
    while signal.value!=rep:
        if time.monotonic()>stop:raise TimeoutError(('sequence',signal.value,rep))
    assert c.string_at(idst,ids.nbytes)==ids.tobytes()
    assert c.string_at(dest,x.nbytes)==(x.tobytes() if rep%2 else bytes(x.nbytes))
    call(rt.cudaStreamSynchronize,s)
call(rt.cudaGraphExecDestroy,exe)
call(rt.cudaGraphDestroy,graph)
g=rng.standard_normal(2048,dtype='f4')
u=rng.standard_normal(2048,dtype='f4')
G,U=alloc(g),alloc(u)
q=np.zeros((64,36),'i1')
Q=alloc(q)
launch(2,[G,U,Q,ci(2048)],(8,1))
launch(3,[X,G,ci(512)],(2,4))
call(rt.cudaStreamSynchronize,s)
np.testing.assert_allclose(read(X,x).reshape(4,2048),x.reshape(4,2048)/(1+np.exp(-g[:4,None])),atol=1e-6)
packed=read(Q,q)
target=(g/(1+np.exp(-g))*u).reshape(64,32)
scale=abs(target).max(axis=1)/127
ds=packed[:,:4].copy().view('f2')
np.testing.assert_allclose(ds[:,0],scale.astype('f2'),rtol=.001)
np.testing.assert_allclose(ds[:,1],target.sum(axis=1).astype('f2'),rtol=.001,atol=3e-6)
np.testing.assert_array_equal(packed[:,4:],np.sign(target)*np.floor(abs(target)/scale[:,None]+.5))
from threading import Thread
ack=alloc(np.zeros(1,'u4'),True)
flag=c.c_uint32.from_address(ack.value)
call(rt.cudaStreamBeginCapture,s,0)
launch(1,[X,I,R,ci(256),ci(x.size),ci(ids.size),dest,idst,seq,ci(1)])
launch(4,[ack,ci(73)])
launch(5,[X,dest,c.c_longlong(x.size//4)])
call(rt.cudaStreamEndCapture,s,ref(graph))
call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
for rep in range(16):
    flag.value=0
    x=rng.standard_normal(8192,dtype='f4')
    def reply():
        stop=time.monotonic()+2
        while signal.value!=rep+65:
            if time.monotonic()>stop:return
        time.sleep(.003)
        c.memmove(dest,x.ctypes.data,x.nbytes)
        flag.value=73
    worker=Thread(target=reply) if rep%2 else None
    if worker:worker.start()
    call(rt.cudaGraphLaunch,exe,s)
    if worker:worker.join()
    else:reply()
    call(rt.cudaStreamSynchronize,s)
    np.testing.assert_array_equal(read(X,x),x)
call(rt.cudaGraphExecDestroy,exe)
call(rt.cudaGraphDestroy,graph)
call(rt.cudaStreamDestroy,s)
for p in dev:call(rt.cudaFree,p)
for p in host:call(rt.cudaFreeHost,p)
rt.__cudaUnregisterFatBinary(h)
print(json.dumps(dict(publish_replays=64,misses=32,hit_only=32,swiglu_blocks=64,scale_rows=4,delayed_replies=16)))
