"""Compare against directly dequantized GGUF rows. No inference engine needed."""
from q4rt import c,ptr,ref,call,rt,s,register,close,alloc,launch,read,np,json,write
import sys
from pathlib import Path
register([b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f16native_gu_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_',
          b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f26swiglu_q8_1_entries_kernelEPKfS3_PKiS5_iP10block_q8_1',
          b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f18native_down_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf',
          b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418fetch_blobs_kernelEPKyPKiP5uint4xS3_',
          b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418rebase_ptrs_kernelEPyPKiyxPKy',
          b'_ZN6strata7kernels28copy_rows_from_mapped_kernelEP6float4PVKS1_xPKiS6_PVKjj',
          b'_ZN6strata7kernels53_GLOBAL__N__ef8df648_20_s2_expert_grouped_cu_9e2602a815add_hits_kernelEPfPKfPKiS6_i',
          b'_ZN6strata7kernels46_GLOBAL__N__e009b333_13_native_moe_cu_6cf9f62114combine_k_vec4ILb0ELb0EEEvPK6float4PKfS5_PS3_xS7_',
          b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f22native_gu_multi_kernelILi23ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_',
          b'_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f18native_down_kernelILi12EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf'])
rng=np.random.default_rng(9007)
ci=c.c_int
ll=c.c_longlong
def dequant(raw,ty,rows):
    b=np.frombuffer(raw,'u1').reshape(-1,{12:144,13:176,23:136}[ty])
    half=lambda pos:b[:,pos:pos+2].copy().view('<f2').astype('f8')
    if ty==23:
        sc=np.unpackbits(b[:,2:4],axis=1,bitorder='little').reshape(-1,8,2)@[16,32]
        sc+=np.stack((b[:,4:8]%16,b[:,4:8]//16),axis=2).reshape(-1,8)
        q=b[:,8:].reshape(-1,8,16)
        code=np.concatenate((q%16,q//16),axis=2)
        table=np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113])
        return (table[code]*(half(0)*(sc-32))[:,:,None]).reshape(rows,-1)
    s=b[:,4:16].astype('i4')
    scales=np.column_stack((s[:,:4]%64,s[:,8:]%16+s[:,:4]//64*16))
    mins=np.column_stack((s[:,4:8]%64,s[:,8:]//16+s[:,4:8]//64*16))
    lo=b[:,-128:].reshape(-1,4,32)
    q=np.stack((lo%16,lo//16),axis=2).reshape(-1,8,32)
    if ty==13:q+=16*np.unpackbits(b[:,16:48,None],axis=-1,bitorder='little').transpose(0,2,1)
    return (q*(scales*half(0))[:,:,None]-(mins*half(2))[:,:,None]).reshape(rows,-1)
def q81(n):
    x=rng.integers(-127,128,(n//32,36),dtype='i1')
    x[:,:4]=np.array([.01,0],'<f2').view('i1')
    return x,x[:,4:].astype('f8').ravel()*float(np.float16(.01))
def check(v,w):
    assert np.isfinite(v).all()
    np.testing.assert_allclose(v,w,atol=2e-5,rtol=3e-5)
    return float(abs(v-w).max())
for layer,gu,down,st,ds in [(0,13,13,1408,352),(3,23,12,1088,288)]:
    sz=[st*512,st*512,ds*2048]
    if len(sys.argv)>1:
        folder=Path(sys.argv[1])
        ent=list(map(int,(folder/'pack-IQ4_XS'/'native_experts.txt').read_text().splitlines()[layer+1].split()[:8]))
        assert ent[1:3]==[gu,down] and ent[4]==sum(sz)
        raws=[]
        with (folder/'trunk40-IQ4_XS.gguf').open('rb') as f:
            for off,n in zip(ent[5:],sz):
                f.seek(off+7*n)
                raws.append(f.read(n))
    else:
        raws=[]
        for n,ty in zip(sz,[gu,gu,down]):
            buf=rng.integers(0,256,(n//{13:176,12:144,23:136}[ty],{13:176,12:144,23:136}[ty]),dtype='u1')
            buf[:,:2 if ty==23 else 4]=np.array([.00005] if ty==23 else [.001,.0001],'<f2').view('u1')
            raws.append(buf.tobytes())
    mat=[dequant(raw,ty,rows) for raw,ty,rows in zip(raws,[gu,gu,down],[512,512,2048])]
    layout=(ll*11)(gu+(down<<32),2048,512,st,ds,sz[0],2*sz[0],sum(sz),0,0,0)
    def arr(*nums):return alloc(np.array(nums,'i4'))
    blob=np.frombuffer(b''.join(raws),'u1')
    B=alloc(blob,True)
    SRC=alloc(np.array([B.value],'u8'))
    stage=alloc(np.zeros_like(blob))
    C=arr(1)
    launch(4,[SRC,C,stage,ll(blob.size//16),ptr()],(384,1))
    launch(5,[SRC,C,stage,ll(blob.size),ptr()])
    call(rt.cudaStreamSynchronize,s)
    np.testing.assert_array_equal(read(stage,blob),blob)
    assert read(SRC,np.empty(1,'u8'))[0]==stage.value
    x,v=q81(2048)
    temp=np.zeros(512,'f4')
    G,U=alloc(temp),alloc(temp)
    Z=arr(0,1)
    launch(9 if layer else 1,[SRC,Z,C,arr(0),alloc(x),layout,G,U],(128,8))
    call(rt.cudaStreamSynchronize,s)
    g,u=read(G,temp),read(U,temp)
    err=[check(g,mat[0]@v),check(u,mat[1]@v)]
    hx=np.zeros((16,36),'i1')
    Q=alloc(hx)
    launch(2,[G,U,Z,C,ci(512),Q],(16,1))
    call(rt.cudaStreamSynchronize,s)
    hx=read(Q,hx)
    hval=(g/(1+np.exp(-g))*u).reshape(16,32)
    scale=np.max(abs(hval),axis=1)/127
    np.testing.assert_allclose(hx[:,:2].copy().view('f2').ravel(),scale.astype('f2'),atol=.000001,rtol=.002)
    refq=np.rint(hval/np.where(scale,scale,1)[:,None])
    assert abs(hx[:,4:]-refq).max()<=1
    vec=(hx[:,4:]*hx[:,:2].copy().view('f2').astype('f8')).ravel()
    parts=rng.standard_normal((8,2048),dtype='f4')
    Y=alloc(np.zeros_like(parts))
    launch(10 if layer else 3,[SRC,Z,C,arr(4),Q,layout,Y],(256,8))
    call(rt.cudaStreamSynchronize,s)
    got=read(Y,parts)
    err.append(check(got[4],mat[2]@vec))
    assert np.count_nonzero(np.delete(got,4,axis=0))==0
    P=alloc(np.zeros_like(parts))
    launch(6,[P,alloc(parts,True),ll(512),arr(4),C,ptr(),ci(0)],(8,1))
    launch(7,[P,Y,arr(4),C,ci(2048)],(8,8))
    weights=rng.random(8,dtype='f4')
    shared=rng.standard_normal(2048,dtype='f4')
    result=alloc(shared)
    launch(8,[P,alloc(weights),alloc(shared),result,ll(512),ptr()],(4,1))
    call(rt.cudaStreamSynchronize,s)
    parts[4]=got[4]
    np.testing.assert_array_equal(read(P,parts),parts)
    err.append(check(read(result,shared),parts.astype('f8').T@weights+shared))
    print(json.dumps(dict(layer=layer,model=len(sys.argv)>1,types=[gu,down],errors=err)))
close()
