"""Check cuBLAS TN mixed precision GEMM, padded strides and partial tiles."""
from q4rt import c,ptr,ref,call,rt,s,alloc,read,close,np,json,time,out
import os
lib=c.WinDLL(str(out/'cublas64_12.dll'))
handle=ptr()
call(lib.cublasCreate_v2,ref(handle))
call(lib.cublasSetStream_v2,handle,s)
rng=np.random.default_rng(12)
for dtype in [2,14]:
    for m,n,k in [(80,13,96),(256,30,8192),(8192,256,2048)]:
        def mat(r,d):
            x=rng.standard_normal((r,d+16),dtype='f4')*.02
            if dtype==2:
                v=x.astype('f2')
                return alloc(v),v.astype('f4')
            bits=(x.view('u4')>>16).astype('u2')
            return alloc(bits),(bits.astype('u4')<<16).view('f4')
        A,w=mat(m,k)
        B,x=mat(n,k)
        y=np.full((n,m+16),-2,'f4')
        Y=alloc(y)
        alpha=c.c_float(.875)
        beta=c.c_float(.125 if n==13 else 0)
        def run():
            call(lib.cublasGemmEx,handle,1,0,m,n,k,ref(alpha),A,dtype,k+16,B,dtype,k+16,ref(beta),Y,0,m+16,68,-1)
            call(rt.cudaStreamSynchronize,s)
        run()
        got=read(Y,y)
        y[:,:m]=alpha.value*(x[:,:k]@w[:,:k].T)+beta.value*y[:,:m]
        np.testing.assert_allclose(got,y,atol=.00001,rtol=.0001)
        t=time.perf_counter()
        for j in range(4):run()
        print(json.dumps(dict(bf16=dtype==14,m=m,n=n,k=k,error=float(abs(got-y).max()),ms=round((time.perf_counter()-t)*250,4))),flush=True)
call(lib.cublasDestroy_v2,handle)
close()
