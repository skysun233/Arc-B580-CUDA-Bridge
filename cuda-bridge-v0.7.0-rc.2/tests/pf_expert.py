"""Compare against directly dequantized GGUF rows. No inference engine needed."""
from q4rt import c,ptr,ref,call,rt,s,register,close,alloc,launch,read,np,json,write
import sys
from pathlib import Path
symbols=[s.encode() for s in ["_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f18i8_quantize_kernelEPKfP10block_q8_1x","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f15i8_tiles_kernelEPKiS3_iPi","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f9i8_kernelILi13ELb1ELi2ELb0ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f9i8_kernelILi23ELb1ELi2ELb0ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f9i8_kernelILi13ELb0ELi2ELb0ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi","_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f9i8_kernelILi12ELb0ELi2ELb0ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi"]]
register(symbols)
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
    # Mixed group sizes exercise empty slots, full tiles, odd tails, and >32.
    widths=[1,0,3,7,8,9,32,37]
    SRC=alloc(np.array([B.value]*len(widths),'u8'))
    C=arr(len(widths))
    rows=sum(widths)
    starts=arr(0,*np.cumsum(widths))
    tiles=arr(*([-1]*(len(widths)+1)))
    launch(2,[starts,C,ci(32),tiles])
    v=rng.normal(size=(rows,64,32)).astype('f4')*.2
    a=np.zeros((rows,64,36),'i1')
    X=alloc(a)
    launch(1,[alloc(v),X,ll(v.size)])
    call(rt.cudaStreamSynchronize,s)
    np.testing.assert_array_equal(read(tiles,np.empty(len(widths)+1,'i4')),[0,*np.cumsum([(n+31)//32 for n in widths])])
    a=read(X,a)
    def unpack(x):return (x[:,:,4:]*x[:,:,:4].copy().view('f4').astype('f8')).reshape(rows,-1)
    np.testing.assert_allclose(unpack(a),v.reshape(rows,-1),atol=.005)
    h=np.zeros((rows,16,36),'i1')
    H=alloc(h)
    y=np.zeros((rows,2048),'f4')
    Y=alloc(y)
    perm=rng.permutation(rows)
    ent=arr(*perm)
    launch(4 if layer else 3,[SRC,starts,C,tiles,ent,X,H,Y,layout,ci(0)],(5,16))
    launch(6 if layer else 5,[SRC,starts,C,tiles,ent,H,ptr(),Y,layout,ci(0)],(5,32))
    call(rt.cudaStreamSynchronize,s)
    h=read(H,h)
    z=unpack(a)[perm]
    g=z@mat[0].T
    ref=(g/(1+np.exp(-g))*(z@mat[1].T)).reshape(rows,16,32)
    d=np.max(abs(ref),axis=2)/127
    np.testing.assert_allclose(h[:,:,:4].copy().view('f4')[:,:,0],d,rtol=1e-4,atol=1e-7)
    assert abs(h[:,:,4:]-np.rint(ref/d[:,:,None])).max()<=1
    err=check(read(Y,y)[perm],unpack(h)@mat[2].T)
    print(json.dumps(dict(layer=layer,rows=rows,down_error=err)))
close()
