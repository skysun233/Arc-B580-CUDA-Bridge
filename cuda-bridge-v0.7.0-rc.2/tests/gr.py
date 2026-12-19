"""Independent GR oracle. Optional --model DIR reads only the first block from a Q4-lite pack."""
from ptx import c,ref,ptr,call,out,json,ptx
from pathlib import Path
import sys,struct
import numpy as np
rt=c.WinDLL(str(out/'cudart64_12.dll'))
class Dim(c.Structure):
    _fields_=[(x,c.c_uint) for x in 'xyz']
Token=c.c_uint64*21
class Batch(c.Structure):
    _fields_=[('a',Token*8),('scratch',ptr),('n',c.c_int)]
assert c.sizeof(Batch)==1360
call(rt.cudaSetDevice,0)
rt.__cudaRegisterFatBinary.restype=ptr
h=ptr(rt.__cudaRegisterFatBinary(ptx))
prefix='_ZN6strata7kernels44_GLOBAL__N__59bbbfdc_11_fused_gr_cu_ba228eea'
specs=[s.split('"')[1] for s in (out.parent/'src/gr_dispatch.h').read_text().splitlines() if '{"' in s]
names=[(prefix+s).encode() for s in specs]
for i,name in enumerate(names):
    rt.__cudaRegisterFunction(h,ptr(i+1),name,name,-1,None,None,None,None,None)
rt.__cudaRegisterFatBinaryEnd(h)
stream=ptr()
call(rt.cudaStreamCreate,ref(stream))
def launch(name,arg,shared=0,bad=False):
    key=ptr(specs.index(name)+1)
    if shared:call(rt.cudaFuncSetAttribute,key,8,shared)
    values=[arg]
    if '_q8_kernel' in name:values.extend([ptr(arg.scratch),ptr(arg.scratch+arg.n*8*260*4)])
    args=(ptr*len(values))(*(c.addressof(v) for v in values))
    rc=rt.cudaLaunchKernel(key,Dim(1,1,1),Dim(256,1,1),args,c.c_size_t(shared),stream)
    if bad:
        assert rc==1,(name,rc)
        rt.cudaGetLastError()
    elif rc:raise RuntimeError(name,rc)
rng=np.random.default_rng(47)
allocated={}
def gpu(x):
    x=np.ascontiguousarray(x)
    buf=np.r_[x.view('u1').ravel(),np.full(64,0xa5,'u1')]
    p=ptr()
    call(rt.cudaMalloc,ref(p),c.c_size_t(buf.nbytes))
    allocated[p.value]=x.nbytes
    call(rt.cudaMemcpy,p,ptr(buf.ctypes.data),c.c_size_t(buf.nbytes),1)
    return p.value
def read(p,n,dtype='f4'):
    x=np.empty(n,dtype)
    call(rt.cudaMemcpy,ptr(x.ctypes.data),ptr(p),c.c_size_t(x.nbytes),2)
    return x
def fill(n):return gpu(np.full(n,np.nan,'f4'))
def sig(x):return 1/(1+np.exp(-x))
def rand(*shape):return rng.standard_normal(shape,dtype='f4')
model=Path(sys.argv[sys.argv.index('--model')+1]) if '--model' in sys.argv else None
def getmat(kind,rows,cols,scale,quant):
    if model:
        f=next(line.split() for line in (model/'index.txt').read_text().splitlines() if line.startswith('blk.0.hc_attn_'+kind+'.weight '))
        assert int(f[4])==rows*cols*(4 if kind=='norm' else 2)
        with (model/'dense.bin').open('rb') as fin:
            fin.seek(int(f[3]))
            x=np.fromfile(fin,'f4' if kind=='norm' else 'u2',rows*cols).reshape(rows,cols)
        if kind=='norm':return gpu(x),0,x
    else:
        if kind=='norm':
            x=1+0.25*rand(rows,cols)
            return gpu(x),0,x
        x=((rand(rows,cols)*scale).view('u4')>>16).astype('u2')
    w=(x.astype('u4')<<16).view('f4')
    if quant:
        w=w.reshape(-1,32)
        s=np.maximum(np.max(np.abs(w),1)/127,1e-20)
        codes=np.rint(w/s[:,None]).astype('i1')
        if quant==2:
            scale=s.astype('f2')[:,None]
            blocks=np.concatenate([scale.view('i1'),codes],axis=1)
            return gpu(blocks),0,(codes*scale.astype('f4')).reshape(rows,cols)
        return gpu(codes),gpu(s),(codes*s[:,None]).reshape(rows,cols)
    return gpu(x),0,w
def run(n,q,final=False,staged=False):
    batch=Batch()
    batch.n=max(1,n)
    if n:batch.scratch=fill(n*8192)
    down,sd,d=getmat('down',256,8192,.025,q)
    up,su,u=getmat('up',8192,256,.06,q)
    inj,_,j=getmat('inject',4,8192,.02,2 if q==2 and n==2 else 0)
    norm,_,w=getmat('norm',4,2048,1,False)
    refs=[]
    for i in range(batch.n):
        t=batch.a[i]
        r,b,v=rand(4,2048),rand(2048),rand(4)
        apply=(i%2==0 and not final)
        t[0]=t[1]=gpu(r)
        t[2:9]=[apply,gpu(b),gpu(v),norm,down,up,0 if final else inj]
        t[9]=struct.unpack('<I',struct.pack('<f',1e-6))[0]
        t[10:14]=[fill(256),fill(4),0 if final else fill(4),fill(2048)]
        t[19:21]=[sd,su]
        if q==2:
            t[14:16]=[down,up]
            t[6]=t[7]=0
            if n==2:t[16],t[8]=inj,0
        if n:t[17]=fill(576)
        if apply:r=r+b*(2*sig(v[:,None]/4))
        rs=1/np.sqrt(np.mean(r*r,axis=1)+1e-6)
        xn=(r*w*rs[:,None]).ravel()
        z=(d@xn)/4
        lo=z*sig(z)
        mix=(xn*sig(u@lo)).reshape(4,-1).mean(axis=0)
        refs.append(dict(r=r,rs=rs,xn=xn,lo=lo,mix=mix,inj=j@xn))
    if q==2 and n==4:
        graph,exe=ptr(),ptr()
        call(rt.cudaStreamBeginCapture,stream,0)
    if q==2:
        launch(f'17gr_down_q8_kernelILi{n}EEEvNS1_7GrMultiEPfS4_',batch)
        launch(f'15gr_up_q8_kernelILi{n}EEEvNS1_7GrMultiEPKfS5_',batch)
        if n==4:
            call(rt.cudaStreamEndCapture,stream,ref(graph))
            call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
            call(rt.cudaGraphLaunch,exe,stream)
    elif n:
        launch('20gr_norm_split_kernelENS1_7GrMultiE' if staged else '20gr_norm_multi_kernelENS1_7GrMultiE',batch)
        if staged:launch(f'21gr_down_staged_kernelILi{n}ELb1EEEvNS1_7GrMultiE',batch,49152)
        else:launch(f'20gr_down_multi_kernelILi1024ELi8ELb{q}EEEvNS1_7GrMultiE',batch,32768)
        launch(f'18gr_up_multi_kernelILi{n}ELb{int(n!=8)}ELb{q}EEEvNS1_7GrMultiE',batch)
    else:
        launch(f'14gr_down_kernelILb{q}EEEvNS0_11FusedGrArgsE',t)
        launch(f'12gr_up_kernelILb{q}EEEvNS0_11FusedGrArgsE',t)
    call(rt.cudaStreamSynchronize,stream)
    errs={}
    for i,expected in enumerate(refs):
        t=batch.a[i]
        if q==2:
            raw=(expected['r']*w).ravel()
            expected_ss=np.sum(expected['r'].reshape(8,-1)**2,axis=1)
            np.testing.assert_allclose(read(batch.scratch+(n*260+i)*32,8),expected_ss,rtol=2e-6)
            part=read(batch.scratch+i*8*260*4,8*260).reshape(8,260)
            proj=np.vstack([d,j]).reshape(260,8,1024)
            expect=(proj*raw.reshape(1,8,1024)).sum(axis=2).T
            np.testing.assert_allclose(part,expect,atol=2e-5,rtol=3e-5)
        for k,p in dict(r=t[0],rs=t[11],xn=(batch.scratch+i*32768 if n else 0),lo=t[10],inj=t[12],mix=t[13]).items():
            if q==2 and k=='xn':continue
            if not p:continue
            y=expected[k].ravel()
            outval=read(p,y.size)
            np.testing.assert_allclose(outval,y,rtol=3e-5,atol=2e-5,err_msg=k)
            errs[k]=max(errs.get(k,0),float(np.max(np.abs(outval-y))))
        if n:
            packed=read(t[17],2304,'u1').reshape(64,36)
            mix=read(t[13],2048).reshape(64,32)
            scale=np.abs(mix).max(axis=1)/127
            ds=packed[:,:4].copy().view('f2')
            np.testing.assert_allclose(ds[:,0],scale.astype('f2'),rtol=.001)
            np.testing.assert_allclose(ds[:,1],mix.sum(axis=1).astype('f2'),rtol=.001,atol=2e-6)
            codes=np.sign(mix)*np.floor(np.abs(mix)/scale[:,None]+.5)
            np.testing.assert_array_equal(packed[:,4:].view('i1'),codes)
    if q==2 and n==4:
        call(rt.cudaGraphExecDestroy,exe)
        call(rt.cudaGraphDestroy,graph)
    if n:
        batch.n=9
        launch('20gr_norm_multi_kernelENS1_7GrMultiE',batch,bad=True)
    else:
        t[10]+=68
        launch(f'14gr_down_kernelILb{q}EEEvNS0_11FusedGrArgsE',t,bad=True)
    for p,size in allocated.items():
        assert (read(p+size,64,'u1')==0xa5).all()
        call(rt.cudaFree,ptr(p))
    allocated.clear()
    print(json.dumps(dict(model=bool(model),batch=n,q=q,final=final,staged=staged,max_abs=errs,guards=True)),flush=True)
for args in [(0,0),(0,0,True),(1,0,False,True),(2,0),(0,1),(8,1),(1,2),(2,2),(8,2),(4,2)]:run(*args)
call(rt.cudaStreamDestroy,stream)
rt.__cudaUnregisterFatBinary(h)
