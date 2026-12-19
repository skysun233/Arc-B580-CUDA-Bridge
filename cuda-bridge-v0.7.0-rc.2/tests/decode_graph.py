"""Benchmark actual CUDA graph replays, using the same packed expert rows and activations in both modes."""
from pathlib import Path
import ast,os,time,sys,statistics
os.environ['ARC07_MOE_WIDE']='1' if sys.argv[2].startswith('wide') else '0'
if sys.argv[2].startswith('ref'):
    os.environ['ARC07_MOE_REFERENCE']='1'
else:
    os.environ.pop('ARC07_MOE_REFERENCE',None)
import numpy as np
from q4rt import c,ptr,ref,call,rt,s,register,close,alloc,launch,read,json,write
src=Path(__file__).resolve()
out=src.parents[1]/'results'
out.mkdir(exist_ok=True)
model=Path(sys.argv[1])
tag=sys.argv[2]
tree=ast.parse(src.with_name('moe.py').read_text(encoding='utf-8'))
names,=[ast.literal_eval(n.args[0]) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='register']
register(names)
reference='ARC07_MOE_REFERENCE' in os.environ
assert reference == tag.startswith('ref')
print('path',tag,'reference' if reference else 'simd32' if os.environ['ARC07_MOE_WIDE']=='1' else 'simd16',flush=True)
rng=np.random.default_rng(7712)
def ints(values):return alloc(np.array(values,'i4'))
def checkpoint(x):
    return x.view('uint8').reshape(-1)
results={}
for layer in [3,0]:
    ent=list(map(int,(model/'pack-IQ4_XS'/'native_experts.txt').read_text().splitlines()[layer+1].split()[:8]))
    gu,d=ent[1:3]
    assert (gu,d)==((23,12) if layer else (13,13))
    st,ds=(1088,288) if layer else (1408,352)
    sizes=[st*512,st*512,ds*2048]
    assert sum(sizes)==ent[4]
    layout=(c.c_longlong*11)(gu+(d<<32),2048,512,st,ds,sizes[0],2*sizes[0],sum(sizes),0,0,0)
    blobs=[]
    with (model/'trunk40-IQ4_XS.gguf').open('rb') as f:
        for expert in [3,7,19,38,45,68,164,215]:
            raw=[]
            for offset,n in zip(ent[5:8],sizes):
                f.seek(offset+n*expert);raw.append(f.read(n))
            assert sum(map(len,raw))==sum(sizes)
            blobs.append(alloc(np.frombuffer(b''.join(raw),'u1')).value)
    table=alloc(np.array(blobs,'u8'))
    for nt in [1,2,4]:
        n=nt*8
        x=rng.integers(-127,128,(nt,64,36),dtype='i1')
        x[:,:,:4]=np.array([.003,0],'<f2').view('i1')
        X=alloc(x)
        G,U,Y=[alloc(np.zeros((n,w),'f4')) for w in [512,512,2048]]
        Q=alloc(np.zeros((n,16,36),'i1'))
        starts=ints(range(0,n+1,nt))
        cnt=ints([8]); items=ints(list(range(nt))*8); dst=ints(rng.permutation(n))
        graph,exe=ptr(),ptr()
        call(rt.cudaStreamBeginCapture,s,0)
        launch(9 if layer else 1,[table,starts,cnt,items,X,layout,G,U],(128,8))
        launch(2,[G,U,starts,cnt,c.c_int(512),Q],(n*2,1))
        launch(10 if layer else 3,[table,starts,cnt,dst,Q,layout,Y],(256,8))
        call(rt.cudaStreamEndCapture,s,ref(graph))
        call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
        def execute(k):
            start=time.perf_counter_ns()
            for _ in range(k):call(rt.cudaGraphLaunch,exe,s)
            call(rt.cudaStreamSynchronize,s)
            return (time.perf_counter_ns()-start)/1000/k
        execute(4)
        timings=[execute(48) for _ in range(13)]
        def capture(passid):
            for buf,name,shape,dtype in [(G,'gate',(n,512),'f4'),(U,'up',(n,512),'f4'),(Q,'hidden',(n,16,36),'i1'),(Y,'down',(n,2048),'f4')]:
                v=read(buf,np.empty(shape,dtype))
                assert np.isfinite(v).all() and np.any(v)
                results[f'L{layer}_{nt}_{passid}_{name}']=v
        capture(0)
        # Same graph, different token values and routing. Some experts receive no tokens.
        x[:,:,4:]=rng.integers(-127,128,x[:,:,4:].shape,dtype='i1')
        write(X,x)
        offsets=np.sort(rng.integers(0,n+1,7,dtype='i4'))
        write(starts,np.array([0,*offsets,n],'i4'))
        write(items,rng.integers(0,nt,n,dtype='i4'))
        write(dst,rng.permutation(n).astype('i4'))
        execute(1)
        capture(1)
        call(rt.cudaGraphExecDestroy,exe)
        call(rt.cudaGraphDestroy,graph)
        row=dict(tag=tag,reference=reference,layer=layer,nt=nt,median_us=round(statistics.median(timings),3),samples_us=timings)
        print(tag,layer,nt,row['median_us'],flush=True)
        with (out/'graph.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
close()
np.savez(out/(tag+'.npz'),**results)
if not reference:
    refname=sys.argv[3] if len(sys.argv)>3 else 'ref1'
    baseline=out/(refname+'.npz')
    if not baseline.is_file():
        raise FileNotFoundError(f"Run decode_graph.py with the reference label {refname} first")
    with np.load(baseline) as data:
        assert set(results)==set(data.files)
        errors={k:int((checkpoint(results[k])!=checkpoint(data[k])).sum()) for k in results}
        print('arrays',len(results),'bytes',sum(v.nbytes for v in results.values()),'different bytes',sum(errors.values()),flush=True)
        if any(errors.values()):raise AssertionError({k:v for k,v in errors.items() if v})
