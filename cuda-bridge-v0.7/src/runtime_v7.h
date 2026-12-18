/* CUDA 12.9 x64 ABI. One Intel device, one stream priority. */
static int unsupported7(const char *fn){
    fprintf(stderr,"[arc07] unsupported: %s\n",fn);
    return set_err(cudaErrorNotSupported);
}
RT_EXPORT int cudaGetDeviceProperties_v2(void *prop,int dev){
    int rc=cudaGetDeviceProperties(prop,dev);
    if(rc)return rc;
    unsigned char *p=prop;
    memset(p+1024,0,8);
    const int pairs[][2]={{308,32},{320,1024},{324,1024},{328,1024},{332,64},
        {336,2147483647},{340,65535},{344,65535},{360,8},{364,0},{388,20},{604,1},{744,1}};
    for(unsigned i=0;i<sizeof(pairs)/sizeof(pairs[0]);i++)memcpy(p+pairs[i][0],&pairs[i][1],4);
    return 0;
}
RT_EXPORT int cudaDeviceGetAttribute(int *p,int attr,int dev){
    if(!p)return set_err(1);
    if(dev!=0)return set_err(101);
    if(ensure_init())return set_err(3);
    switch(attr){
    case 1:case 2:case 3:*p=1024;break;
    case 4:*p=64;break;
    case 5:*p=INT_MAX;break;
    case 6:case 7:*p=65535;break;
    case 10:*p=32;break;
    case 16:*p=20;break;
    case 41:case 115:*p=1;break;
    case 75:*p=8;break;
    case 8:case 19:case 76:case 83:case 95:case 97:case 99:*p=0;break;
    default:return unsupported7(__func__);
    }
    return set_err(0);
}
RT_EXPORT int cudaInitDevice(int dev,unsigned flags,unsigned reserved){
    if(flags||reserved)return set_err(1);
    return cudaSetDevice(dev);
}
RT_EXPORT int cudaRuntimeGetVersion(int *version){
    if(!version)return set_err(1);
    *version=12090;return set_err(0);
}
RT_EXPORT int cudaDriverGetVersion(int *version){
    if(!version)return set_err(1);
    if(ensure_init())return set_err(3);
    typedef int (WINAPI *Fn)(int*);
    Fn query=DRIVER7(Fn,cuDriverGetVersion);
    return set_err(query?map_cu_err(query(version)):801);
}
RT_EXPORT int cudaEventQuery(void *event){
    if(ensure_init())return set_err(3);
    typedef int (WINAPI *Fn)(void*);
    Fn query=DRIVER7(Fn,cuEventQuery);
    int rc=query?query(event):801;
    return rc==600?600:set_err(map_cu_err(rc));
}
RT_EXPORT int cudaStreamQuery(void *stream){
    if(ensure_init())return set_err(3);
    typedef int (WINAPI *Fn)(void*);
    Fn query=DRIVER7(Fn,arcStreamQuery);
    int rc=query?query(stream):801;
    return rc==600?600:set_err(map_cu_err(rc));
}
RT_EXPORT int cudaDeviceGetStreamPriorityRange(int *lo,int *hi){
    if(lo)*lo=0;
    if(hi)*hi=0;
    return set_err(0);
}
RT_EXPORT int cudaStreamCreateWithPriority(void **stream,unsigned flags,int priority){
    (void)priority;return cudaStreamCreateWithFlags(stream,flags);
}
RT_EXPORT int cudaDeviceCanAccessPeer(int *can,int dev,int peer){
    if(!can)return set_err(1);
    if(dev||peer)return set_err(101);
    *can=0;return set_err(0);
}
RT_EXPORT int cudaMemcpyPeer(void *dst,int d,const void *src,int s,size_t n){
    if(s||d)return set_err(101);
    return cudaMemcpy(dst,src,n,cudaMemcpyDeviceToDevice);
}
RT_EXPORT int cudaMemcpyPeerAsync(void *dst,int d,const void *src,int s,size_t n,void *stream){
    if(s||d)return set_err(101);
    return cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToDevice,stream);
}
static int range7(size_t pitch,size_t width,size_t height){
    return pitch>=width && (height<=1||pitch<=(SIZE_MAX-width)/(height-1));
}
RT_EXPORT int cudaMemcpy2DAsync(void *dst,size_t dp,const void *src,size_t sp,size_t w,size_t h,int kind,void *stream){
    if(!w||!h)return set_err(0);
    if(!dst||!src||!range7(dp,w,h)||!range7(sp,w,h))return set_err(1);
    for(size_t i=0;i<h;i++){
        int rc=cudaMemcpyAsync((char*)dst+i*dp,(const char*)src+i*sp,w,kind,stream);
        if(rc)return rc;
    }
    return set_err(0);
}
RT_EXPORT int cudaMemset2DAsync(void *dst,size_t dp,int value,size_t w,size_t h,void *stream){
    if(!w||!h)return set_err(0);
    if(!dst||!range7(dp,w,h))return set_err(1);
    for(size_t i=0;i<h;i++){
        int rc=cudaMemsetAsync((char*)dst+i*dp,value,w,stream);
        if(rc)return rc;
    }
    return set_err(0);
}
typedef struct {int type,dev; void *device,*host;} PtrInfo7;
RT_EXPORT int cudaPointerGetAttributes(PtrInfo7 *info,void *p){
    if(!info||!p)return set_err(1);
    if(ensure_init())return set_err(3);
    typedef int (WINAPI *Fn)(const void*);
    Fn pinned=DRIVER7(Fn,arcIsPinned);
    int gpu=0;
    if(g_rt.cuPointerIsDevice(&gpu,(uintptr_t)p,1))return set_err(1);
    int host=pinned&&pinned(p);
    *info=(PtrInfo7){gpu?2:host?1:0,0,gpu||host?p:NULL,gpu?NULL:p};
    return set_err(0);
}
RT_EXPORT int cudaHostGetDevicePointer(void **dev,void *host,unsigned flags){
    if(flags||!dev)return set_err(1);
    PtrInfo7 attr;
    int rc=cudaPointerGetAttributes(&attr,host);
    if(rc)return rc;
    if(attr.type!=1)return set_err(1);
    *dev=attr.device;return set_err(0);
}
RT_EXPORT int cudaGetDriverEntryPointByVersion(const char *symbol,void **p,unsigned ver,uint64_t flags,int *status){
    if(!p||!symbol)return set_err(1);
    if(ensure_init())return set_err(3);
    *p=NULL;
    if(ver<=12090 && flags<=1 && !strncmp(symbol,"cu",2) && !strstr(symbol,"_v")){
        /* Only stable, unversioned driver entry points with matching prototypes. */
        static const char *allowed[]={"cuInit","cuDeviceGet","cuDeviceGetCount","cuDeviceGetName","cuCtxSynchronize","cuModuleLoadData","cuModuleGetFunction","cuLaunchKernel"};
        for(unsigned i=0;i<sizeof(allowed)/sizeof(*allowed);i++)
            if(!strcmp(symbol,allowed[i]))*p=(void*)(uintptr_t)GetProcAddress(g_rt.mod,symbol);
    }
    if(status)*status=*p?0:1;
    return set_err(*p?0:801);
}
/* Fail explicitly on unsupported CUDA 12 entry points. Win64 uses a
   single calling convention. No output or graph state is fabricated. */
#define REJECT7(fn) RT_EXPORT int fn(void){return unsupported7(#fn);}
REJECT7(cudaGraphAddChildGraphNode)
REJECT7(cudaGraphAddNode)
REJECT7(cudaGraphConditionalHandleCreate)
REJECT7(cudaGraphCreate)
REJECT7(cudaGraphGetEdges_v2)
REJECT7(cudaGraphGetNodes)
REJECT7(cudaGraphKernelNodeGetAttribute)
REJECT7(cudaGraphKernelNodeGetParams)
REJECT7(cudaGraphKernelNodeSetAttribute)
REJECT7(cudaGraphNodeGetDependencies_v2)
REJECT7(cudaGraphNodeGetType)
REJECT7(cudaGraphUpload)
REJECT7(cudaDeviceDisablePeerAccess)
REJECT7(cudaDeviceEnablePeerAccess)
REJECT7(cudaDeviceGetP2PAttribute)
REJECT7(cudaDeviceGetPCIBusId)
REJECT7(cudaDeviceSetLimit)
REJECT7(cudaGetSymbolAddress)
REJECT7(cudaHostRegister)
REJECT7(cudaHostUnregister)
REJECT7(cudaLaunchHostFunc)
REJECT7(cudaMemcpyFromSymbol)
REJECT7(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)
REJECT7(cudaOccupancyMaxActiveClusters)
REJECT7(cudaProfilerStart)
REJECT7(cudaProfilerStop)
REJECT7(cudaStreamGetCaptureInfo_v2)
REJECT7(cudaStreamGetCaptureInfo_v3)
REJECT7(cudaStreamSetAttribute)
