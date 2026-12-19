"""Exercise multi-token pages, sparse selection, chunk merge and output checks."""
from q4rt import c,ptr,call,rt,s,register,close,alloc,launch,read,np,json,write
register([b'_ZN6strata7kernels47_GLOBAL__N__5c048236_14_native_rope_cu_7790182816norm_rope_kernelILb0EEEvPKfiS4_PfiifffffffPKiS7_NS0_7RopeTabE',
          b'_ZN6strata7kernels40_GLOBAL__N__1ee6c48a_8_kv_q8_cu_d6ef906319kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib',
          b'_ZN6strata7kernels54_GLOBAL__N__b117042c_21_native_qsa_indexer_cu_a917396e6appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE',
          b'_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be25block_scores_multi_kernelEPKfS3_S3_PKiixPfbNS0_12QsaScoreRowsE',
          b'_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be21block_topk_reg_kernelILi33EEEvPKfPKixxPi',
          b'_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_chunk_kernelILi1ELb0ELb0ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix',
          b'_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_merge_kernelEPKfS3_S3_iPfx',
          b'_ZN6strata7kernels46_GLOBAL__N__be6f9c07_13_native_qsa_cu_b9cf0d994gateEPKfS3_Pfii',
          b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418argmax_rows_kernelEPKfiiiPNS1_6ArgRowEPfPi',
          b'_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b423logits_nonfinite_kernelEPKfiiPj'])

rng=np.random.default_rng(441)
i,f,p=c.c_int,c.c_float,c.c_longlong
def rand(*shape):return rng.standard_normal(shape,dtype='f4')
def sync():call(rt.cudaStreamSynchronize,s)
def ck(v,w,atol=1e-5):
    np.testing.assert_allclose(v,w,atol=atol,rtol=1e-5)
    return float(np.max(abs(v-w)))
# Write a 4-token window straddling a page, deliberately permute page addresses.
tab=rng.permutation(20).astype('i4')
page=alloc(tab)
step=np.array([[j,j+1,(j+1)//4,j+1] for j in range(66,70)],'i4')
steps=alloc(step)
cache=rng.integers(-127,128,(2,20,2,4,4,64),dtype='i1')
scales=np.full(cache.shape[:-1],.014,'f2')
K,V=map(alloc,cache)
ks,vs=map(alloc,scales)
cur=rand(2,4,2,4,64)
launch(2,[K,V,ks,vs,page,steps,*map(alloc,cur),i(2),i(256),i(4),(p*8)(),i(4),i(512),c.c_byte(0)],(2,4,8))
sync()
for j in range(4):
    pos=step[j,0]
    d=(abs(cur[:,j]).max(-1)/127).astype('f2')
    cache[:,tab[pos//4],:,pos%4]=np.clip(np.rint(cur[:,j]/d[...,None]),-127,127)
    scales[:,tab[pos//4],:,pos%4]=d
for t,(v,w) in enumerate([(K,ks),(V,vs)]):
    np.testing.assert_array_equal(read(v,cache[t]),cache[t])
    np.testing.assert_array_equal(read(w,scales[t]),scales[t])
cap=2051
sel=np.full((4,cap),-1,'i4')
ids=alloc(sel)
score=np.zeros((4,20),'f4')
scores=alloc(score)
pool=rand(20,128)
dead=rand(128)
query=rand(4,4,128)
launch(4,[alloc(pool),alloc(dead),alloc(query),steps,i(4),p(20),scores,c.c_byte(1),(p*17)()],(256,1))
launch(5,[scores,steps,p(20),p(cap),ids],(4,1))
sync()
sv=read(scores,score)
got=read(ids,sel)
for r,(_,n,b,_) in enumerate(step):
    assert np.array_equal(got[r,:n],np.arange(n))
    ref=np.maximum(0,pool[:b]@query[r].T).sum(1)
    ck(sv[r,:b],ref,3e-5)
    if n%4:assert sv[r,b]>=1e9
# Select with ties at the threshold, including partial blocks.
step[:,3]=65
write(steps,step)
score[:]=rng.integers(0,4,score.shape)
write(scores,score)
launch(5,[scores,steps,p(20),p(cap),ids],(4,1))
sync()
got=read(ids,sel)
for r,(_,n,b,w) in enumerate(step):
    take=np.sort(np.argsort(-np.repeat(score[r],4)[:n],kind='stable')[:w])
    np.testing.assert_array_equal(got[r,:w],take)
q=rand(4,16,256)
pools=(p*10)(0,0,K.value,V.value,ks.value,vs.value,0,0,page.value,0)
stride=136288
scratch=np.zeros((4,stride),'f4')
A,M,S=[alloc(scratch) for _ in range(3)]
Y=alloc(np.zeros_like(q))
launch(6,[alloc(q),pools,ids,steps,i(2),i(4),f(.0625),A,M,S,i(33),i(cap),p(stride)],(33,2,4))
launch(7,[A,M,S,i(33),Y,p(stride)],(16,4))
sync()
kv=(cache*scales.astype('f8')[...,None])[:,tab].transpose(0,1,3,2,4,5).reshape(2,80,2,256)
ref=np.empty_like(q)
for r in range(4):
    for h in range(16):
        k,v=kv[:,got[r,:65],h//8]
        z=k@q[r,h]/16
        w=np.exp(z-z.max())
        ref[r,h]=w@v/w.sum()
err=ck(read(Y,q),ref)
full=rand(4,16,2,256)
launch(8,[Y,alloc(full),Y,i(64),i(256)],(64,1))
sync()
ck(read(Y,q),ref/(1+np.exp(-full[:,:,1])))
logits=rand(4,8192)
logits[0,7]=logits[0,40]=100
logits[1,21]=np.nan
logits[2,101]=np.inf
logits[3,:]=-np.inf
L=alloc(logits)
iv=np.zeros(4,'i4')
I=alloc(iv)
flags=np.zeros((4,16),'u4')
F=alloc(flags)
launch(9,[L,i(8192),i(4096),i(5),ptr(),ptr(),I],(2,4))
launch(10,[L,i(8192),i(512),F],(16,4))
sync()
np.testing.assert_array_equal(read(I,iv),np.nanargmax(logits,axis=1)+5)
np.testing.assert_array_equal(read(F,flags),(~np.isfinite(logits)).reshape(4,16,-1).any(-1))
close()
print(json.dumps(dict(kv_cross_page=True,topk=True,attention_error=err,logits=True)))
