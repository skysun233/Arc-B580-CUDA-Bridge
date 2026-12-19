"""Over 2 * 1024 ring events plus staging and DMA events."""
from ptx import c,ref,ptr,call,out,json
rt=c.WinDLL(str(out/'cudart64_12.dll'))
call(rt.cudaSetDevice,0)
slots=[]
try:
    for i in range(768):
        buf=ptr()
        call(rt.cudaMallocHost,ref(buf),c.c_size_t(4096))
        events=[]
        slots.append((buf,events))
        for j in range(3):
            ev=ptr()
            call(rt.cudaEventCreateWithFlags,ref(ev),2)
            events.append(ev)
            if i==0 and j==0:
                call(rt.cudaStreamWaitEvent,None,ev,0)
                call(rt.cudaDeviceSynchronize)
            call(rt.cudaEventRecord,ev,None)
    call(rt.cudaDeviceSynchronize)
    for buf,events in slots:
        for ev in events:call(rt.cudaEventQuery,ev)
    assert rt.cudaGraphCreate(ref(ptr()),0)==801
    assert rt.cudaGetLastError()==801
    print(json.dumps(dict(events=2304,buffers=768,all_ready=True,unsupported_graph=801)))
finally:
    for buf,events in slots:
        for ev in events:call(rt.cudaEventDestroy,ev)
        call(rt.cudaFreeHost,buf)
