import ctypes as c
from pathlib import Path
import os, json
out=Path(__file__).resolve().parents[1]/"out"
os.chdir(out)
os.environ["ARC_CUDA_DISABLE_CACHE"]="1"
driver=c.WinDLL(str(out/'nvcuda.dll'))
ptr=c.c_void_p
ref=c.byref
ptx=b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry vector_add(.param .u64 X,.param .u64 Y,.param .u64 Z,.param .u32 N){
 .reg .pred %p<2>;
 .reg .b32 %r<6>;
 .reg .b64 %rd<8>;
 .reg .f32 %f<4>;
 ld.param.u64 %rd1,[X];
 ld.param.u64 %rd2,[Y];
 ld.param.u64 %rd3,[Z];
 ld.param.u32 %r4,[N];
 mov.u32 %r1,%ctaid.x;
 mov.u32 %r2,%ntid.x;
 mov.u32 %r3,%tid.x;
 mad.lo.u32 %r5,%r1,%r2,%r3;
 setp.ge.u32 %p1,%r5,%r4;
 @%p1 bra DONE;
 mul.wide.u32 %rd4,%r5,4;
 add.u64 %rd5,%rd1,%rd4;
 add.u64 %rd6,%rd2,%rd4;
 add.u64 %rd7,%rd3,%rd4;
 ld.global.f32 %f1,[%rd5];
 ld.global.f32 %f2,[%rd6];
 add.rn.f32 %f3,%f1,%f2;
 st.global.f32 [%rd7],%f3;
 DONE:
 ret;
}
"""
def call(fn,*args):
    rc=fn(*args)
    if rc:raise RuntimeError(fn.__name__,rc)
def test(runtime=False, source=ptx, wide=False):
    drv=driver
    ctx,mod,fn=ptr(),ptr(),ptr()
    n=10003
    size=n+64
    A=c.c_float*size
    x=A(*[(i%521-250)*0.125 for i in range(size)])
    y=A(*[(i%347-222)*0.25 for i in range(size)])
    z=A(*([-999.0]*size))
    addr=[ptr(),ptr(),ptr()]
    if runtime:
        rt=c.WinDLL(str(out/'cudart64_12.dll'))
        call(rt.cudaSetDevice,0)
    else:
        call(drv.cuInit,0)
        call(drv.cuCtxCreate_v2,ref(ctx),0,0)
    try:
        for dev,host in zip(addr,(x,y,z)):
            call(drv.cuMemAlloc_v2,ref(dev),c.c_size_t(c.sizeof(host)))
            call(drv.cuMemcpyHtoD_v2,dev,host,c.c_size_t(c.sizeof(host)))
        count=c.c_uint64(n) if wide else c.c_uint(n)
        args=(ptr*4)(*[c.addressof(a) for a in addr+[count]])
        if not runtime:
            assert drv.cuModuleLoadData(ref(mod),ptx.replace(b'add.rn.f32',b'not_supported'))==801
            call(drv.cuModuleLoadDataEx,ref(mod),ptx,0,None,None)
            call(drv.cuModuleGetFunction,ref(fn),mod,b'vector_add')
            call(drv.cuLaunchKernel,fn,(n+63)//64,1,1,64,1,1,0,None,args,None)
        else:
            class D(c.Structure):
                _fields_=[('x',c.c_uint),('y',c.c_uint),('z',c.c_uint)]
            rt.__cudaRegisterFatBinary.restype=ptr
            handle=ptr(rt.__cudaRegisterFatBinary(source))
            assert handle
            key=ptr(12345)
            rt.__cudaRegisterFunction(handle,key,b'vector_add',b'vector_add',-1,None,None,None,None,None)
            rt.__cudaRegisterFatBinaryEnd(handle)
            attr=c.create_string_buffer(144)
            call(rt.cudaFuncGetAttributes,attr,key)
            call(rt.cudaLaunchKernel,key,D((n+63)//64,1,1),D(64,1,1),args,c.c_size_t(0),None)
            assert rt.cudaLaunchKernel(ptr(9999),D(1,1,1),D(64,1,1),args,c.c_size_t(0),None)==801
        call(drv.cuCtxSynchronize)
        call(drv.cuMemcpyDtoH_v2,z,addr[2],c.c_size_t(c.sizeof(z)))
        err=max(abs(z[i]-x[i]-y[i]) for i in range(n))
        assert err==0 and all(a==-999 for a in z[n:]), (err,list(z[:4]))
        print(json.dumps(dict(runtime=runtime,n=n,max_abs_error=err,guard_unchanged=True)))
        if runtime: rt.__cudaUnregisterFatBinary(handle)
    finally:
        if mod:call(drv.cuModuleUnload,mod)
        for p in addr:
            if p:call(drv.cuMemFree_v2,p)
        if ctx:call(drv.cuCtxDestroy_v2,ctx)
if __name__=='__main__':
    import sys,struct
    if '--fatbin' in sys.argv:
        # PTX record in CUDA fatbinary v1, using an LZ4 final literal run.
        code=ptx.replace(b'.u32 N',b'.u64 N').replace(b'ld.param.u32 %r4',b'ld.param.u64 %rd7').replace(
            b'setp.ge.u32 %p1,%r5,%r4;',b'cvt.u64.u32 %rd4,%r5; setp.ge.u64 %p1,%rd4,%rd7;').replace(
            b'mul.wide.u32 %rd4,%r5,4;',b'shl.b64 %rd4,%rd4,2;')+b'\0'
        q,r=divmod(len(code)-15,255)
        packed=b'\xf0'+b'\xff'*q+bytes([r])+code
        pad=packed+b'\0'*(-len(packed)%8)
        record=bytearray(64)
        struct.pack_into('<HHIQI',record,0,1,0x101,64,len(pad),len(packed))
        struct.pack_into('<I',record,40,0x2000)
        struct.pack_into('<Q',record,56,len(code))
        image=c.create_string_buffer(struct.pack('<IHHQ',0xba55ed50,1,16,len(record)+len(pad))+record+pad)
        wrapper=c.create_string_buffer(struct.pack('<IIQQ',0x466243b1,1,c.addressof(image),0))
        test(True,wrapper,True)
    else:
        test('--runtime' in sys.argv)
