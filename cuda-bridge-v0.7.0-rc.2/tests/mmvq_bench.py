"""Synthetic 2048-wide output projection. Time complete launches, not host submission."""
from q4rt import c,ptr,call,rt,s,register,close,alloc,launch,read,np,json
import time,os
register([b'_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c24native_small_mmvq_kernelINS1_8Q80BlockELi8ELb0EEEvPKT_PKNS1_8Q81BlockEPfii'])
rows=65536
rng=np.random.default_rng(102)
w=rng.integers(-128,128,(rows,64,34),dtype='i1')
w[:,:,:2]=np.array([.001],dtype='f2').view('i1')
x=rng.integers(-128,128,(64,36),dtype='i1')
x[:,:4]=np.array([.01,0],dtype='f2').view('i1')
y=np.zeros(rows,'f4')
W,X,Y=map(alloc,[w,x,y])
args=[W,X,Y,c.c_int(2048),c.c_int(rows)]
samples=[]
for rep in range(14):
    t=time.perf_counter()
    for _ in range(10):launch(1,args,(rows,1))
    call(rt.cudaStreamSynchronize,s)
    samples.append((time.perf_counter()-t)*100)
actual=read(Y,y)
ref=np.einsum('ijk,jk->i',w[:,:,2:].astype('i4'),x[:,4:].astype('i4'))*float(np.float16(.001))*float(np.float16(.01))
np.testing.assert_allclose(actual,ref,rtol=3e-5,atol=5e-6)
ms=np.median(samples[3:])
print(json.dumps(dict(reference=bool(os.getenv('ARC07_MMVQ_REFERENCE')),rows=rows,ms=ms,GBs=w.nbytes/ms/1e6,max_abs=abs(actual-ref).max())))
close()
