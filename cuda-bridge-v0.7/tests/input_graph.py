"""Exercise mapped token IDs -> Q8_0 lookup -> residual streams on graph replay."""
from ptx import c,ref,ptr,call,out,json,ptx
import numpy as np
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class Dim(c.Structure):
    _fields_=[(x,c.c_uint) for x in 'xyz']
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
handle=ptr(rt.__cudaRegisterFatBinary(ptx))
names=[b'_ZN6strata7kernels27copy_i32_from_mapped_kernelEPiPVKix',
       b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f17embed_rows_kernelEiPKhyPKixPf',
       b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b424broadcast_streams_kernelEPKfPfxi',
       b'_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c27native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi']
for i,s in enumerate(names):
    rt.__cudaRegisterFunction(handle,ptr(i+1),s,s,-1,None,None,None,None,None)
rt.__cudaRegisterFatBinaryEnd(handle)
stream,graph,exe,host,table,tokens,emb,r=[ptr() for _ in range(8)]
call(rt.cudaStreamCreate,ref(stream))
call(rt.cudaHostAlloc,ref(host),c.c_size_t(8),2)
call(rt.cudaHostAlloc,ref(table),c.c_size_t(2176*5),2)
for p,n in [(tokens,8),(emb,16384),(r,65536)]:
    call(rt.cudaMalloc,ref(p),c.c_size_t(n))
rng=np.random.default_rng(2026)
x=rng.integers(-128,128,(5,64,32),dtype='i1')
scales=rng.uniform(.001,.2,(5,64,1)).astype('f2')
packed=np.concatenate([scales.view('i1'),x],axis=-1)
c.memmove(table,packed.ctypes.data,packed.nbytes)
expected=(x*scales.astype('f4')).reshape(5,2048)
ids=(c.c_int32*2).from_address(host.value)
def launch(key,args,gx,gy):
    a=(ptr*len(args))(*(c.addressof(i) for i in args))
    call(rt.cudaLaunchKernel,ptr(key),Dim(gx,gy,1),Dim(32 if key==2 else 256,1,1),a,c.c_size_t(0),stream)
call(rt.cudaStreamBeginCapture,stream,0)
launch(1,[tokens,host,c.c_int64(2)],1,1)
launch(2,[c.c_int(8),table,c.c_uint64(2176),tokens,c.c_int64(2048),emb],8,2)
launch(3,[emb,r,c.c_int64(2048),c.c_int(4)],32,2)
call(rt.cudaStreamEndCapture,stream,ref(graph))
call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
result=np.empty((2,4,2048),'f4')
for pair in [[0,4],[1,2],[3,3],[4,0]]:
    ids[:]=pair
    call(rt.cudaGraphLaunch,exe,stream)
    call(rt.cudaStreamSynchronize,stream)
    call(rt.cudaMemcpy,ptr(result.ctypes.data),r,c.c_size_t(result.nbytes),2)
    np.testing.assert_array_equal(result,np.repeat(expected[pair,None,:],4,axis=1))
call(rt.cudaGraphExecDestroy,exe)
call(rt.cudaGraphDestroy,graph)
vals=np.zeros((5,32),'f4')
vals[1,:5]=[127,-127,.5,-.5,2.5]
vals[2,:]=2e8
vals[3,:]=-2e8
vals[4,:]=np.arange(32)-16
call(rt.cudaMemcpy,emb,ptr(vals.ctypes.data),c.c_size_t(vals.nbytes),1)
launch(4,[emb,r,c.c_int(vals.size)],1,1)
call(rt.cudaStreamSynchronize,stream)
quant=np.empty((len(vals),36),'i1')
call(rt.cudaMemcpy,ptr(quant.ctypes.data),r,c.c_size_t(quant.nbytes),2)
ds=quant[:,:4].copy().view('f2')
scale=np.minimum(np.abs(vals).max(axis=1)/127,65504)
np.testing.assert_array_equal(ds[:,0],scale.astype('f2'))
np.testing.assert_array_equal(ds[:,1],np.clip(vals.sum(axis=1),-65504,65504).astype('f2'))
frac=vals/np.where(scale==0,1,scale)[:,None]
np.testing.assert_array_equal(quant[:,4:],np.clip(np.sign(frac)*np.floor(np.abs(frac)+.5),-127,127))
call(rt.cudaStreamDestroy,stream)
for p in (tokens,emb,r):call(rt.cudaFree,p)
for p in (host,table):call(rt.cudaFreeHost,p)
rt.__cudaUnregisterFatBinary(handle)
print(json.dumps(dict(graph_replays=4,values=4*result.size,q81_blocks=len(vals),exact=True)))
