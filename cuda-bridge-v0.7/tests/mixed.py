"""Column-major non-square matrices, both input types, four transpose layouts."""
import struct,itertools
from ptx import c,ref,ptr,call,out,json
rt=c.WinDLL(str(out/'cudart64_12.dll'))
bl=c.WinDLL(str(out/'cublas64_12.dll'))
h=ptr()
call(rt.cudaSetDevice,0)
call(bl.cublasCreate_v2,ref(h))
m,n,k=17,11,13
def encode(values,dtype):
    if dtype==2:return struct.pack('<'+str(len(values))+'e',*values)
    return b''.join(struct.pack('<f',x)[2:] for x in values)
def upload(data):
    p=ptr()
    call(rt.cudaMalloc,ref(p),c.c_size_t(len(data)))
    call(rt.cudaMemcpy,p,data,c.c_size_t(len(data)),1)
    return p
def case(ta,tb,dtype):
    x=lambda i,j: ((i*5+j*13)%31-15)/8
    y=lambda i,j: ((i*7+j*11)%37-18)/8
    a=upload(encode([x(i,j) for i in range(m) for j in range(k)] if ta else [x(i,j) for j in range(k) for i in range(m)],dtype))
    b=upload(encode([y(i,j) for i in range(k) for j in range(n)] if tb else [y(i,j) for j in range(n) for i in range(k)],dtype))
    z=upload(struct.pack('<f',0.5)*m*n)
    try:
        alpha=c.c_float(1.5);beta=c.c_float(0.25)
        call(bl.cublasGemmEx,h,ta,tb,m,n,k,ref(alpha),a,dtype,k if ta else m,b,dtype,n if tb else k,ref(beta),z,0,m,68,-1)
        arr=(c.c_float*(m*n))()
        call(rt.cudaDeviceSynchronize)
        call(rt.cudaMemcpy,arr,z,c.c_size_t(c.sizeof(arr)),2)
        ideal=[1.5*sum(x(i,t)*y(t,j) for t in range(k))+0.125 for j in range(n) for i in range(m)]
        err=max(abs(s-t) for s,t in zip(arr,ideal))
        assert err==0,(ta,tb,dtype,err)
        return err
    finally:
        for p in (a,b,z):call(rt.cudaFree,p)
errs=[case(*args) for args in itertools.product([0,1],[0,1],[2,14])]
call(bl.cublasDestroy_v2,h)
print(json.dumps(dict(mixed_layouts=len(errs),max_abs_error=max(errs))))
