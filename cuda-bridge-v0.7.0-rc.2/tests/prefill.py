"""Batched Q8 projection, compare to integer CPU products."""
from q4rt import c,alloc,launch,read,close,register,np,json,rt,s,call
import time,sys
names=["_ZN6strata7prefill3mmq47_GLOBAL__N__8651dbfd_14_moe_helpers_cu_6cdd721b11iota_kernelEPix","_ZN6strata7kernels47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b3027quantize_f16_to_q8_1_kernelEPKtPNS1_8Q81BlockEx","_ZN6strata7kernels31dense_i8_tc_q8_smem_bm32_kernelEPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels29dense_i8_tc_q8_cpasync_kernelILi8ELi1ELi1ELb0EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels29dense_i8_tc_q8_cpasync_kernelILi8ELi1ELi1ELb1EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels26dense_i8_tc_q8_smem_kernelILi8ELi1ELi1EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels26dense_i8_tc_q8_smem_kernelILi8ELi1ELi2EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels26dense_i8_tc_q8_smem_kernelILi8ELi1ELi3EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels26dense_i8_tc_q8_smem_kernelILi8ELi1ELi4EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii","_ZN6strata7kernels26dense_i8_tc_q8_smem_kernelILi4ELi2ELi4EEEvPKhPKNS0_47_GLOBAL__N__e4325532_14_dense_i8_tc_cu_22ce7b308Q81BlockEPfiii"]
symbols=[x.encode() for x in names]
register(symbols)
i=c.c_int
l=c.c_longlong
a=np.full(1027,-7,'i4')
p=alloc(a)
launch(1,[p,l(1025)])
call(rt.cudaStreamSynchronize,s)
a[:1025]=np.arange(1025)
np.testing.assert_array_equal(read(p,a),a)
rng=np.random.default_rng(778)
m,k=2051,2048
b=k//32
w=rng.integers(-127,128,(m,b,34),dtype='i1')
w[:,:,:2]=rng.uniform(.0001,.003,(m,b,1)).astype('f2').view('i1')
if '--model' in sys.argv:
    from gguf_rows import directory
    with open(sys.argv[sys.argv.index('--model')+1],'rb') as f:
        tensors=directory(f)
        (cols,rows),kind,pos=tensors['blk.0.attn_qkv.weight']
        assert kind==8 and cols==k and rows>=m
        f.seek(pos)
        w=np.fromfile(f,dtype='i1',count=w.size).reshape(w.shape)
W=alloc(w)
for n in [1,7,8,9,35,128,256]:
    x=rng.normal(0,.2,(n,b,32)).astype('f2')
    x[0,0]=0
    x[0,1,0]=np.inf
    z=np.where(np.isfinite(x),x,0).astype('f4')
    d=np.max(abs(z),axis=2)/127
    q=np.rint(z/np.where(d[:,:,None]>0,d[:,:,None],1)).astype('i1')
    X=alloc(x)
    buf=np.zeros((n,b,36),'i1')
    Q=alloc(buf)
    launch(2,[X,Q,l(n*b)])
    call(rt.cudaStreamSynchronize,s)
    packed=read(Q,buf)
    np.testing.assert_array_equal(packed[:,:,4:],q)
    np.testing.assert_array_equal(packed[:,:,:2].copy().view('f2')[:,:,0],d.astype('f2'))
    sums=z
    while sums.shape[-1]>1:
        left,right=np.split(sums,2,axis=2)
        sums=left+right
    np.testing.assert_array_equal(packed[:,:,2:4].copy().view('f2'),sums.astype('f2'))
    y=np.full(n*m+9,-77,'f4');Y=alloc(y)
    args=[W,Q,Y,i(k),i(m),i(n)]
    wf=w[:,:,2:].astype('f4')*w[:,:,:2].copy().view('f2')
    xf=q.astype('f4')*d.astype('f2')[:,:,None]
    ref=xf.reshape(n,k)@wf.reshape(m,k).T
    for key in range(3,len(names)+1):
        launch(key,args)
        call(rt.cudaStreamSynchronize,s)
        out=read(Y,y)
        np.testing.assert_array_equal(out[-9:],-77)
        got=out[:-9].reshape(n,m)
        np.testing.assert_allclose(got,ref,atol=1e-5,rtol=1e-4)
    t=time.perf_counter()
    for _ in range(10):launch(3,args)
    call(rt.cudaStreamSynchronize,s)
    print(json.dumps(dict(tokens=n,rows=m,ms=round((time.perf_counter()-t)*100,4),max_abs=float(abs(got-ref).max()))),flush=True)
close()
