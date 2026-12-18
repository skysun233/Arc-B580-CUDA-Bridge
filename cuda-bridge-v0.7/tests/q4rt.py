"""Small driver for native Q4-lite kernel tests."""
from ptx import c,ptr,ref,call,out,json,ptx
import numpy as np,time
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class D(c.Structure):
    _fields_=[(k,c.c_uint) for k in 'xyz']
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
h=ptr(rt.__cudaRegisterFatBinary(ptx))
def register(names):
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
    call(rt.cudaLaunchKernel,ptr(key),D(*(grid if len(grid)==3 else (*grid,1))),D(1024 if key==1 else 256,1,1),arr,c.c_size_t(0),s)
def close():
    call(rt.cudaStreamDestroy,s)
    for p in dev:call(rt.cudaFree,p)
    for p in host:call(rt.cudaFreeHost,p)
    rt.__cudaUnregisterFatBinary(h)
