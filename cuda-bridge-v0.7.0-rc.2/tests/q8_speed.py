"""Compare graph replays of real Q8_0 model rows, including a nonzero scale per activation block."""
from q4rt import c,ptr,ref,call,rt,s,register,close,alloc,D,read,np,json,write
from gguf_rows import directory
from pathlib import Path
import sys,os,time,statistics
tag=sys.argv[1]
out=Path(__file__).resolve().parents[1]/'results'
out.mkdir(exist_ok=True)
rng=np.random.default_rng(10331)
base='_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c24native_'
names=['small_mmvq_kernelINS1_8Q80BlockELi8ELb0EEEvPKT_PKNS1_8Q81BlockEPfii']
names.extend(f'mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi{n}ELi4ELi1ELb0ELb0EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiS9_SD_' for n in range(2,5))
symbols=[(base+name).encode() for name in names]
register(symbols)
values={}
with open(sys.argv[2],'rb') as f:
    tensors=directory(f)
    for name in ('attn_qkv','ssm_out','ffn_down_shexp','ffn_gate_shexp'):
        (width,rows),kind,offset=tensors[f'blk.0.{name}.weight']
        assert kind==8 and rows%8==0
        f.seek(offset)
        b=width//32
        raw=np.fromfile(f,dtype='i1',count=rows*b*34)
        W=alloc(raw)
        for n in (1,2,3,4):
            x=rng.integers(-127,128,(n,b,36),dtype='i1')
            x[:,:,:2]=rng.uniform(.0001,.004,(n,b,1)).astype('f2').view('i1')
            x[:,:,2:4]=0
            if 'only1' in sys.argv and n!=1:
                rng.integers(-127,128,(n,b,32),dtype='i1')
                continue
            y=np.full((n*rows+16,),-123456,'f4')
            X,Y=alloc(x),alloc(y)
            args=[W,X,Y,c.c_int(width),c.c_int(rows)]
            if n>1:args.extend([ptr(),ptr()])
            graph,exe=ptr(),ptr()
            argv=(ptr*len(args))(*(c.addressof(a) for a in args))
            call(rt.cudaStreamBeginCapture,s,0)
            for _ in range(8):
                call(rt.cudaLaunchKernel,ptr(n),D(rows,1,1),D(32,4,1),argv,c.c_size_t(0),s)
            call(rt.cudaStreamEndCapture,s,ref(graph))
            call(rt.cudaGraphInstantiateWithFlags,ref(exe),graph,c.c_uint64(0))
            def replay():
                start=time.perf_counter_ns()
                for _ in range(6):call(rt.cudaGraphLaunch,exe,s)
                call(rt.cudaStreamSynchronize,s)
                return (time.perf_counter_ns()-start)/48000
            replay()
            med=round(statistics.median(replay() for _ in range(11)),3)
            for it in [0,1]:
                if it:
                    x[:,:,4:]=rng.integers(-127,128,(n,b,32),dtype='i1')
                    write(X,x)
                    replay()
                got=read(Y,y)
                assert np.all(got[-16:]==-123456) and np.all(np.isfinite(got)) and np.all(got[:-16]!=-123456)
                values[f'{name}_{n}_{it}']=got[:-16]
            call(rt.cudaGraphExecDestroy,exe)
            call(rt.cudaGraphDestroy,graph)
            row=dict(tag=tag,key=name,cols=n,rows=rows,width=width,median_us=med)
            print(name,n,med,flush=True)
            with (out/'q8.jsonl').open('a') as fp:fp.write(json.dumps(row)+'\n')
close()
if tag!='baseline':
    with np.load(out/'baseline.npz') as orig:
        diff={k:int(np.count_nonzero(v.view('u1')!=orig[k].view('u1'))) for k,v in values.items()}
        print('arrays',len(diff),'different bytes',sum(diff.values()),flush=True)
        if any(diff.values()):raise AssertionError({k:d for k,d in diff.items() if d})
np.savez(out/(tag+'.npz'),**values)
