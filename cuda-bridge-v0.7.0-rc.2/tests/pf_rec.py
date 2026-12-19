"""Test the prefill recurrence across chunk boundaries, including final state."""
from q4rt import c,call,rt,s,register,close,alloc,launch,read,np
symbols=[b'_ZN6strata7prefill43_GLOBAL__N__39ed115f_10_kernels_cu_2011067d24gdn_rec_cols_warp_kernelEPfPKfS4_S4_S2_x']
register(symbols)
rng=np.random.default_rng(42)
def rnd(*shape):return rng.normal(size=shape).astype('f4')
state=rnd(128,32,128)*.04
S=alloc(state)
for n in [1,17,127]:
    h=rnd(n,8192)
    qk=h[:,:4096].reshape(n,2,16,128)
    qk/=np.linalg.norm(qk,axis=-1,keepdims=True)
    gate=-rng.uniform(.001,.3,(n,32)).astype('f4')
    beta=rng.uniform(0,1,(n,32)).astype('f4')
    y=np.zeros((n,32,128),'f4')
    Y=alloc(y)
    launch(1,[S,alloc(h),alloc(gate),alloc(beta),Y,c.c_longlong(n)],(128,1))
    call(rt.cudaStreamSynchronize,s)
    for j in range(n):
        q,k=np.tile(qk[j],(1,2,1)).transpose(0,2,1)
        state*=np.exp(gate[j])[None,:,None]
        delta=(h[j,4096:].reshape(32,128)-(state*k[:,:,None]).sum(0))*beta[j,:,None]
        state+=k[:,:,None]*delta
        y[j]=(state*q[:,:,None]).sum(0)/np.sqrt(128.)
    for got,want in [(read(Y,y),y),(read(S,state),state)]:
        np.testing.assert_allclose(got,want,rtol=3e-5,atol=3e-6)
    print('GDN state and output PASS',n)
close()
