"""Check both GR activation ABIs and nonblocking expert metadata updates."""
from q4rt import c,ptr,call,rt,s,register,close,alloc,launch,read,np
symbols=[name.encode() for name in ["_ZN6strata7prefill43_GLOBAL__N__39ed115f_10_kernels_cu_2011067d15gr_silu4_kernelEPK6float4P5uint2x","_ZN6strata7prefill43_GLOBAL__N__39ed115f_10_kernels_cu_2011067d14gr_silu_kernelEPKfPtS4_x","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f20i8_put_record_kernelENS1_8I8RecArgEPji"]]
register(symbols)
x=np.linspace(-25,25,1028,dtype='f4')
src=alloc(x)
want=x/4/(1+np.exp(-x/4))
def bf(x):
    u=x.view('u4')
    return ((u+32767+((u>>16)&1))>>16).astype('u2')
for op in (1,2):
    pad=np.full(len(x)+17,0x5abc,'u2')
    dst,lo=alloc(pad),alloc(pad)
    launch(op,[src,dst,c.c_longlong(len(x)//4)] if op==1 else [src,dst,lo,c.c_longlong(len(x))])
    call(rt.cudaStreamSynchronize,s)
    y=read(dst,pad)
    np.testing.assert_array_equal(y[:len(x)],bf(want))
    np.testing.assert_array_equal(y[len(x):],pad[len(x):])
    if op==2:
        low=read(lo,pad)
        fp=lambda u:(u.astype('u4')<<16).view('f4')
        np.testing.assert_allclose(fp(y[:len(x)])+fp(low[:len(x)]),want,rtol=3e-5,atol=1e-7)
print('GR SiLU x/4, vector, scalar, BF16 residual: PASS')
n=64
buf=np.full((n,132),0xabcdef,'u4')
dst=alloc(buf)
rng=np.random.default_rng(375)
arg=(c.c_uint32*128)()
for j in range(n):
    count=(1,17,32,63,64,87,127,128)[j%8]
    buf[j,:count]=rng.integers(0,2**32,count,dtype='u4')
    c.memmove(arg,buf[j].ctypes.data,count*4)
    launch(3,[arg,ptr(dst.value+j*buf.strides[0]),c.c_int(count)])
    c.memset(arg,0,512)
call(rt.cudaStreamSynchronize,s)
np.testing.assert_array_equal(read(dst,buf),buf)
print('64 queued records, tails and destination guards: PASS')
close()
