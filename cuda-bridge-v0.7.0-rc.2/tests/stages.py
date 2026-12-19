"""Test ordered host acknowledgements across one 40-layer graph; never run user code."""
import statistics,os
from q4rt import c,ptr,ref,call,rt,s,register,close,alloc,launch,read,json,write,np,time
register([b'_ZN6strata7kernels27doorbell_publish_res_kernelEPKfPKiS4_iiiPfPiPji',
          b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b419wait_flag_ge_kernelEPVKjj',
          b'_ZN6strata7kernels23copy_from_mapped_kernelEP6float4PVKS1_x'])
ci=c.c_int
def mapped(n):
    p=alloc(np.zeros(n,dtype='u4'),True)
    return p,(c.c_uint32*n).from_address(p.value)
ids=np.arange(8,dtype='i4')
resident=np.arange(256,dtype='i4')
resident[3]=-1
x=np.zeros(2048,dtype='f4')
X,I,R=map(alloc,[x,ids,resident])
dest=alloc(x,True)
idst=alloc(ids,True)
ack,flag=mapped(1)
seq,signal=mapped(1)
graph,exe=ptr(),ptr()
layers=40
for cuts in (1,3):
    call(rt.cudaStreamBeginCapture,s,0)
    for layer in range(layers):
        launch(1,[X,I,R,ci(256),ci(x.size),ci(ids.size),dest,idst,seq,ci(1)])
        for k in range(cuts):
            launch(2,[ack,ci(1+layer)])
            launch(3,[X,dest,c.c_longlong(x.size//4)])
    call(rt.cudaStreamEndCapture,s,ref(graph))
    call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
    samples=[]
    for rep in range(29):
        flag[0]=signal[0]=0
        x[:]=rep
        write(X,x)
        mem=(c.c_float*x.size).from_address(dest.value)
        st=time.perf_counter_ns()
        call(rt.cudaGraphLaunch,exe,s)
        for layer in range(layers):
            while signal[0]!=layer+1:
                if time.perf_counter_ns()-st>2_000_000_000:raise TimeoutError((layer,signal[0]))
            assert mem[0]==rep+layer and mem[-1]==rep+layer
            mem[0]=mem[-1]=rep+layer+1
            flag[0]=layer+1
        call(rt.cudaStreamSynchronize,s)
        samples.append((time.perf_counter_ns()-st)/1e6)
        x[0]=x[-1]=rep+layers
        np.testing.assert_array_equal(read(X,x),x)
        np.testing.assert_array_equal(np.ctypeslib.as_array((ci*8).from_address(idst.value)),ids)
    call(rt.cudaGraphExecDestroy,exe)
    call(rt.cudaGraphDestroy,graph)
    print(json.dumps(dict(mode=os.getenv('ARC07_STAGE_IMM'),cuts=layers*cuts,ms=round(statistics.median(samples[4:]),3),p90=round(float(np.percentile(samples[4:],90)),3))),flush=True)
close()
