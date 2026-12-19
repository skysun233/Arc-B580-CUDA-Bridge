"""Reference the recurrent path with independent NumPy operations."""
from ptx import c,ptr,ref,call,out,json,ptx
import numpy as np
import sys,time,statistics
from pathlib import Path
tag=sys.argv[1] if len(sys.argv)>1 else ''
dest=Path(__file__).resolve().parents[1]/'results'
if tag:
    dest.mkdir(exist_ok=True)
snapshots={}
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class D(c.Structure):
    _fields_=[(k,c.c_uint) for k in 'xyz']
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
h=ptr(rt.__cudaRegisterFatBinary(ptx))
prefix='_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b4'
names=['24gdn_conv_l2_multi_kernelEPfPKfS4_S2_iifib','19gdn_ab_multi_kernelILi1ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii',
       '18gdn_conv_ab_kernelILi4ELb1EEEviPfPKfS5_S3_iifibS5_PKtS7_S5_S5_S3_S3_iii',
       '20gdn_ab_tiled8_kernelEPKfPKtS5_S3_S3_PfS6_iiii']
for a in (0,1):
    for q in (0,1):names.append(f'26gdn_step_norm_multi_kernelILb{a}ELb{q}EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE')
symbols=[(prefix+n).encode() for n in names]
if '--abi' in sys.argv:
    with open(sys.argv[sys.argv.index('--abi')+1],'rb') as f:entries={l.split()[0] for l in f if l.strip()}
    assert all(n in entries for n in symbols)
for i,n in enumerate(symbols):rt.__cudaRegisterFunction(h,ptr(i+1),n,n,-1,None,None,None,None,None)
rt.__cudaRegisterFatBinaryEnd(h)
s=ptr()
call(rt.cudaStreamCreate,ref(s))
rng=np.random.default_rng(55)
def rand(*shape):return rng.standard_normal(shape,dtype='f4')
buf={}
def put(x):
    p=ptr()
    x=np.ascontiguousarray(x)
    raw=np.r_[x.view('u1').ravel(),np.full(32,183,'u1')]
    call(rt.cudaMalloc,ref(p),c.c_size_t(raw.size))
    buf[p.value]=x
    call(rt.cudaMemcpy,p,ptr(raw.ctypes.data),c.c_size_t(raw.size),1)
    return p
def read(p):
    x=buf[p.value]
    raw=np.empty(x.nbytes+32,'u1')
    call(rt.cudaMemcpy,ptr(raw.ctypes.data),p,c.c_size_t(raw.size),2)
    assert (raw[-32:]==183).all()
    return raw[:-32].view(x.dtype).reshape(x.shape)
def launch(i,values,grid,block):
    arr=(ptr*len(values))(*(c.addressof(x) for x in values))
    call(rt.cudaLaunchKernel,ptr(i+1),D(*grid,1),D(*block,1),arr,c.c_size_t(0),s)
def sig(x):return 1/(1+np.exp(-x))
def run(t,commit,pack,begin=0):
    C=8192
    hist=rand(C,3)
    qkv=rand(t,C)
    weights=rand(C,4)*.4
    hp,qp,wp=map(put,(hist,qkv,weights))
    hv=put(np.zeros_like(qkv))
    ci,cf=c.c_int,c.c_float
    eps=1e-6
    conv=[hp,qp,wp,hv,ci(C),ci(32),cf(eps),ci(0),c.c_uint8(commit and t==1)]
    x=rand(t,2048)
    w=((rand(2,32,2048)*.01).view('u4')>>16).astype('u2')
    wa,wb=(w.astype('u4')<<16).view('f4')
    dt,rate=rand(32),-np.abs(rand(32))
    gate,beta=put(np.zeros((t,32),'f4')),put(np.zeros((t,32),'f4'))
    ab=[put(x),put(w[0]),put(w[1]),put(dt),put(rate),gate,beta,ci(2048),ci(32),ci(t)]
    state=rand(128,32,128)*.05
    z=rand(t,32,128)
    gamma=1+rand(128)*.1
    st,yp=put(state),put(np.zeros_like(z))
    count=t-1 if t>1 and commit else t
    keep=put(np.array([count],'i4')) if commit else ptr()
    xq=put(np.zeros(((t-begin)*128,36),'i1')) if pack else ptr()
    args=[st,hv,ci(C),gate,beta,put(z),put(gamma),cf(eps),yp,ci(16),ci(32),ci(t),keep,ci(begin),xq,c.create_string_buffer(200)]
    graph,exe=ptr(),ptr()
    call(rt.cudaStreamBeginCapture,s,0)
    if t==4:
        launch(2,[ci(64),*conv,*ab],(96,t),(128,1))
    else:
        launch(0,conv,(64,t),(128,1))
        launch(1 if t==1 else 3,[*ab,ci(0)],(32,(t+7)//8),(64,1))
    launch(4+2*int(not commit and not begin)+int(pack),args,(32,1),(128,4))
    call(rt.cudaStreamEndCapture,s,ref(graph))
    call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
    call(rt.cudaGraphLaunch,exe,s)
    call(rt.cudaStreamSynchronize,s)
    seq=np.vstack([hist.T,qkv])
    conv_ref=np.stack([(seq[i:i+4].T*weights).sum(axis=1) for i in range(t)])
    a=(conv_ref*sig(conv_ref)).reshape(t,64,128)
    a[:,:32]/=np.sqrt(np.sum(a[:,:32]**2,axis=2,keepdims=True)+eps)
    np.testing.assert_allclose(read(hv).reshape(a.shape),a,rtol=1e-5,atol=2e-6)
    np.testing.assert_array_equal(read(hp),seq[1:4].T if t==1 and commit else hist)
    g=np.logaddexp(0,x@wa.T+dt)*rate
    b=sig(x@wb.T)
    np.testing.assert_allclose(read(gate),g,rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(read(beta),b,rtol=1e-5,atol=1e-6)
    y=np.zeros_like(z)
    current=state.copy()
    for i in range(count):
        q,k,v=np.split(a[i],[16,32])
        q,k=np.tile(q,(2,1)),np.tile(k,(2,1))
        current*=np.exp(g[i])[None,:,None]
        residual=(v-np.einsum('rhj,hr->hj',current,k))*b[i,:,None]
        current+=k.T[:,:,None]*residual[None,:,:]
        if i<begin:continue
        o=np.einsum('rhj,hr->hj',current,q)/np.sqrt(128.)
        y[i]=o*gamma*sig(z[i])/np.sqrt(np.mean(o**2,axis=1,keepdims=True)+eps)
    got=read(yp)
    np.testing.assert_allclose(got,y,rtol=1e-4,atol=4e-5)
    if commit:np.testing.assert_allclose(read(st),current,rtol=1e-4,atol=3e-6)
    else:np.testing.assert_array_equal(read(st),state)
    if pack:
        packed=read(xq)[:(count-begin)*128]
        flat=got[begin:count].reshape(-1,32)
        scale=np.abs(flat).max(axis=1)/127
        ds=packed[:,:4].copy().view('f2')
        np.testing.assert_allclose(ds[:,0],scale.astype('f2'),rtol=.001)
        np.testing.assert_allclose(ds[:,1],flat.sum(1).astype('f2'),rtol=.001,atol=3e-6)
        np.testing.assert_array_equal(packed[:,4:],np.sign(flat)*np.floor(abs(flat)/scale[:,None]+.5))
    if tag:
        key=f'{t}_{commit}_{pack}_{begin}'
        snapshots[key+'_y']=got
        snapshots[key+'_state']=read(st)
        if pack:snapshots[key+'_quant']=read(xq)
        if not commit:
            def sample():
                start=time.perf_counter_ns()
                for _ in range(40):call(rt.cudaGraphLaunch,exe,s)
                call(rt.cudaStreamSynchronize,s)
                return (time.perf_counter_ns()-start)/40000
            median=statistics.median(sample() for _ in range(13))
            print('replay_us',tag,key,round(median,3),flush=True)
            with (dest/'gdn.jsonl').open('a') as file:
                file.write(json.dumps(dict(tag=tag,case=key,us=median))+'\n')
    call(rt.cudaGraphExecDestroy,exe)
    call(rt.cudaGraphDestroy,graph)
    for p in buf:call(rt.cudaFree,ptr(p))
    buf.clear()
    print(json.dumps(dict(tokens=t,commit=commit,pack=pack,begin=begin,max_abs=float(np.max(abs(y-got))))),flush=True)
for spec in [(1,True,False),(1,False,True),(4,False,False),(4,True,True,1),(8,False,True)]:run(*spec)
if tag:
    for spec in [(2,False,True),(3,False,True),(4,False,True),(3,True,True,1),(8,True,False,3),(16,False,False),(64,False,True)]:run(*spec)
    if tag!='g-ref':
        with np.load(dest/'g-ref.npz') as refdata:
            diffs={k:np.count_nonzero(v.view('u1')!=refdata[k].view('u1')) for k,v in snapshots.items()}
            print('arrays',len(diffs),'different bytes',sum(diffs.values()),flush=True)
            if any(diffs.values()):raise ValueError({k:d for k,d in diffs.items() if d})
    np.savez(dest/(tag+'.npz'),**snapshots)
call(rt.cudaStreamDestroy,s)
rt.__cudaUnregisterFatBinary(h)
