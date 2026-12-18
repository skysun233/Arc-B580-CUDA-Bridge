/*
 * Arc-B580-CUDA-Bridge v0.7 - CUDA Runtime ABI subset (cudart64_12.dll)
 * Forwards CUDA Runtime API calls (including CUDA Graphs, stream event wait, and
 * CUDA 12 stream-ordered async memory pools) directly to nvcuda.dll on Arc B580.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define RT_EXPORT __declspec(dllexport)

enum {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorInvalidValue = 1,
    cudaErrorInvalidDevice = 101,
    cudaErrorNotSupported = 801,
    cudaErrorUnknown = 999
};

enum {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

typedef int (WINAPI *pfn_cuInit)(unsigned);
typedef int (WINAPI *pfn_cuDeviceGetCount)(int *);
typedef int (WINAPI *pfn_cuDeviceGet)(int *, int);
typedef int (WINAPI *pfn_cuDeviceGetName)(char *, int, int);
typedef int (WINAPI *pfn_cuDeviceTotalMem_v2)(size_t *, int);
typedef int (WINAPI *pfn_cuCtxCreate_v2)(void **, unsigned, int);
typedef int (WINAPI *pfn_cuCtxGetCurrent)(void **);
typedef int (WINAPI *pfn_cuCtxSynchronize)(void);
typedef int (WINAPI *pfn_cuStreamCreate)(void **, unsigned);
typedef int (WINAPI *pfn_cuStreamSynchronize)(void *);
typedef int (WINAPI *pfn_cuStreamDestroy_v2)(void *);
typedef int (WINAPI *pfn_cuStreamWaitEvent)(void *, void *, unsigned);
typedef int (WINAPI *pfn_cuStreamBeginCapture_v2)(void *, unsigned);
typedef int (WINAPI *pfn_cuStreamEndCapture)(void *, void **);
typedef int (WINAPI *pfn_cuStreamIsCapturing)(void *, int *);
typedef int (WINAPI *pfn_cuGraphInstantiate)(void **, void *, void **, char *, size_t);
typedef int (WINAPI *pfn_cuGraphInstantiateWithFlags)(void **, void *, uint64_t);
typedef int (WINAPI *pfn_cuGraphLaunch)(void *, void *);
typedef int (WINAPI *pfn_cuGraphDestroy)(void *);
typedef int (WINAPI *pfn_cuGraphExecDestroy)(void *);
typedef int (WINAPI *pfn_cuEventCreate)(void **, unsigned);
typedef int (WINAPI *pfn_cuEventRecord)(void *, void *);
typedef int (WINAPI *pfn_cuEventSynchronize)(void *);
typedef int (WINAPI *pfn_cuEventElapsedTime)(float *, void *, void *);
typedef int (WINAPI *pfn_cuEventDestroy_v2)(void *);
typedef int (WINAPI *pfn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef int (WINAPI *pfn_cuMemAlloc_v2)(uint64_t *, size_t);
typedef int (WINAPI *pfn_cuMemFree_v2)(uint64_t);
typedef int (WINAPI *pfn_cuDeviceGetDefaultMemPool)(void **, int);
typedef int (WINAPI *pfn_cuMemPoolTrimTo)(void *, size_t);
typedef int (WINAPI *pfn_cuMemPoolSetAttribute)(void *, int, void *);
typedef int (WINAPI *pfn_cuMemPoolGetAttribute)(void *, int, void *);
typedef int (WINAPI *pfn_cuMemAllocAsync)(uint64_t *, size_t, void *);
typedef int (WINAPI *pfn_cuMemFreeAsync)(uint64_t, void *);
typedef int (WINAPI *pfn_cuMemHostAlloc)(void **, size_t, unsigned);
typedef int (WINAPI *pfn_cuMemFreeHost)(void *);
typedef int (WINAPI *pfn_cuMemcpyHtoD_v2)(uint64_t, const void *, size_t);
typedef int (WINAPI *pfn_cuMemcpyDtoH_v2)(void *, uint64_t, size_t);
typedef int (WINAPI *pfn_cuMemcpyDtoD_v2)(uint64_t, uint64_t, size_t);
typedef int (WINAPI *pfn_cuMemcpyHtoDAsync_v2)(uint64_t, const void *, size_t, void *);
typedef int (WINAPI *pfn_cuMemcpyDtoHAsync_v2)(void *, uint64_t, size_t, void *);
typedef int (WINAPI *pfn_cuMemcpyDtoDAsync_v2)(uint64_t, uint64_t, size_t, void *);
typedef int (WINAPI *pfn_cuMemsetD8_v2)(uint64_t, unsigned char, size_t);
typedef int (WINAPI *pfn_cuMemsetD8Async)(uint64_t, unsigned char, size_t, void *);
typedef int (WINAPI *pfn_cuPointerIsDevice)(int *, uint64_t, size_t);

static struct {
    HMODULE mod;
    int ready;
    int cur_dev;
    pfn_cuInit cuInit;
    pfn_cuDeviceGetCount cuDeviceGetCount;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuDeviceTotalMem_v2 cuDeviceTotalMem_v2;
    pfn_cuCtxCreate_v2 cuCtxCreate_v2;
    pfn_cuCtxGetCurrent cuCtxGetCurrent;
    pfn_cuCtxSynchronize cuCtxSynchronize;
    pfn_cuStreamCreate cuStreamCreate;
    pfn_cuStreamSynchronize cuStreamSynchronize;
    pfn_cuStreamDestroy_v2 cuStreamDestroy_v2;
    pfn_cuStreamWaitEvent cuStreamWaitEvent;
    pfn_cuStreamBeginCapture_v2 cuStreamBeginCapture_v2;
    pfn_cuStreamEndCapture cuStreamEndCapture;
    pfn_cuStreamIsCapturing cuStreamIsCapturing;
    pfn_cuGraphInstantiate cuGraphInstantiate;
    pfn_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
    pfn_cuGraphLaunch cuGraphLaunch;
    pfn_cuGraphDestroy cuGraphDestroy;
    pfn_cuGraphExecDestroy cuGraphExecDestroy;
    pfn_cuEventCreate cuEventCreate;
    pfn_cuEventRecord cuEventRecord;
    pfn_cuEventSynchronize cuEventSynchronize;
    pfn_cuEventElapsedTime cuEventElapsedTime;
    pfn_cuEventDestroy_v2 cuEventDestroy_v2;
    pfn_cuMemGetInfo_v2 cuMemGetInfo_v2;
    pfn_cuMemAlloc_v2 cuMemAlloc_v2;
    pfn_cuMemFree_v2 cuMemFree_v2;
    pfn_cuDeviceGetDefaultMemPool cuDeviceGetDefaultMemPool;
    pfn_cuMemPoolTrimTo cuMemPoolTrimTo;
    pfn_cuMemPoolSetAttribute cuMemPoolSetAttribute;
    pfn_cuMemPoolGetAttribute cuMemPoolGetAttribute;
    pfn_cuMemAllocAsync cuMemAllocAsync;
    pfn_cuMemFreeAsync cuMemFreeAsync;
    pfn_cuMemHostAlloc cuMemHostAlloc;
    pfn_cuMemFreeHost cuMemFreeHost;
    pfn_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    pfn_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    pfn_cuMemcpyDtoD_v2 cuMemcpyDtoD_v2;
    pfn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_v2;
    pfn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_v2;
    pfn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync_v2;
    pfn_cuMemsetD8_v2 cuMemsetD8_v2;
    pfn_cuMemsetD8Async cuMemsetD8Async;
    pfn_cuPointerIsDevice cuPointerIsDevice;
} g_rt = {0};

static _Thread_local int last_err7;
static int set_err_at(int err,const char *where) {
    if(err && err!=600 && getenv("ARC07_TRACE_ERRORS"))
        fprintf(stderr,"[arc07] runtime %s returned %d\n",where,err);
    if(err)last_err7 = err;
    return err;
}
#define set_err(rc) set_err_at((rc),__func__)

static int map_cu_err(int cu) {
    switch (cu) {
    case 0: return cudaSuccess;
    case 1: return cudaErrorInvalidValue;
    case 2: return cudaErrorMemoryAllocation;
    case 3:
    case 4:
    case 201: return cudaErrorInitializationError;
    case 101: return cudaErrorInvalidDevice;
    case 801: return cudaErrorNotSupported;
    default: return cudaErrorUnknown;
    }
}

static HMODULE load_sibling_driver(void) {
    HMODULE h = NULL;

    HMODULE self = NULL;
    char dir[MAX_PATH];
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCSTR)(uintptr_t)&load_sibling_driver, &self)) {
        DWORD n = GetModuleFileNameA(self, dir, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            char *slash = strrchr(dir, '\\');
            if (slash) {
                snprintf(slash + 1, (size_t)(MAX_PATH - (slash + 1 - dir)), "nvcuda.dll");
                h = LoadLibraryA(dir);
                if (h && GetProcAddress(h,"arcKernelInfo")) return h;
                if (h) FreeLibrary(h);
            }
        }
    }
    return NULL;
}

static int ensure_init(void) {
    if (g_rt.ready) return cudaSuccess;

    g_rt.mod = load_sibling_driver();
    if (!g_rt.mod) return set_err(cudaErrorInitializationError);

#define LOAD(fn) do { g_rt.fn = (pfn_##fn)(uintptr_t)GetProcAddress(g_rt.mod, #fn); if (!g_rt.fn) return set_err(cudaErrorInitializationError); } while (0)
    LOAD(cuInit);
    LOAD(cuDeviceGetCount);
    LOAD(cuDeviceGet);
    LOAD(cuDeviceGetName);
    LOAD(cuDeviceTotalMem_v2);
    LOAD(cuCtxCreate_v2);
    LOAD(cuCtxGetCurrent);
    LOAD(cuCtxSynchronize);
    LOAD(cuStreamCreate);
    LOAD(cuStreamSynchronize);
    LOAD(cuStreamDestroy_v2);
    LOAD(cuStreamWaitEvent);
    LOAD(cuStreamBeginCapture_v2);
    LOAD(cuStreamEndCapture);
    LOAD(cuStreamIsCapturing);
    LOAD(cuGraphInstantiate);
    LOAD(cuGraphInstantiateWithFlags);
    LOAD(cuGraphLaunch);
    LOAD(cuGraphDestroy);
    LOAD(cuGraphExecDestroy);
    LOAD(cuEventCreate);
    LOAD(cuEventRecord);
    LOAD(cuEventSynchronize);
    LOAD(cuEventElapsedTime);
    LOAD(cuEventDestroy_v2);
    LOAD(cuMemGetInfo_v2);
    LOAD(cuMemAlloc_v2);
    LOAD(cuMemFree_v2);
    LOAD(cuDeviceGetDefaultMemPool);
    LOAD(cuMemPoolTrimTo);
    LOAD(cuMemPoolSetAttribute);
    LOAD(cuMemPoolGetAttribute);
    LOAD(cuMemAllocAsync);
    LOAD(cuMemFreeAsync);
    LOAD(cuMemHostAlloc);
    LOAD(cuMemFreeHost);
    LOAD(cuMemcpyHtoD_v2);
    LOAD(cuMemcpyDtoH_v2);
    LOAD(cuMemcpyDtoD_v2);
    LOAD(cuMemcpyHtoDAsync_v2);
    LOAD(cuMemcpyDtoHAsync_v2);
    LOAD(cuMemcpyDtoDAsync_v2);
    LOAD(cuMemsetD8_v2);
    LOAD(cuMemsetD8Async);
    LOAD(cuPointerIsDevice);
#undef LOAD

    int rc = g_rt.cuInit(0);
    if (rc != 0) return set_err(map_cu_err(rc));

    void *ctx = NULL;
    rc = g_rt.cuCtxGetCurrent(&ctx);
    if (rc == 0 && !ctx) {
        int dev = 0;
        rc = g_rt.cuDeviceGet(&dev, 0);
        if (rc != 0) return set_err(map_cu_err(rc));
        rc = g_rt.cuCtxCreate_v2(&ctx, 0, dev);
        if (rc != 0) return set_err(map_cu_err(rc));
    }
    g_rt.ready = 1;
    g_rt.cur_dev = 0;
    return cudaSuccess;
}

RT_EXPORT int cudaGetLastError(void) {
    int e = last_err7;
    last_err7 = cudaSuccess;
    return e;
}

RT_EXPORT int cudaPeekAtLastError(void) {
    return last_err7;
}

RT_EXPORT const char *cudaGetErrorString(int error) {
    switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInitializationError: return "initialization error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorNotSupported: return "operation not supported";
    default: return "unknown driver error";
    }
}

RT_EXPORT int cudaGetDeviceCount(int *count) {
    if (!count) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuDeviceGetCount(count)));
}

RT_EXPORT int cudaSetDevice(int device) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    if (device != 0) return set_err(cudaErrorInvalidDevice);
    g_rt.cur_dev = 0;
    return set_err(cudaSuccess);
}

RT_EXPORT int cudaGetDevice(int *device) {
    if (!device) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    *device = g_rt.cur_dev;
    return set_err(cudaSuccess);
}

RT_EXPORT int cudaGetDeviceProperties(void *prop, int device) {
    if (!prop) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    if (device != 0) return set_err(cudaErrorInvalidDevice);

    uint8_t *p = (uint8_t *)prop;
    memset(p, 0, 1024);
    rc = g_rt.cuDeviceGetName((char *)p, 256, 0);
    if (rc != 0) return set_err(map_cu_err(rc));

    size_t total = 0;
    rc = g_rt.cuDeviceTotalMem_v2(&total, 0);
    if (rc != 0) return set_err(map_cu_err(rc));
    /* CUDA 12 cudaDeviceProp layout: totalGlobalMem at offset 288 */
    memcpy(p + 288, &total, sizeof(size_t));
    return set_err(cudaSuccess);
}

RT_EXPORT int cudaMemGetInfo(size_t *free_b, size_t *total_b) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemGetInfo_v2(free_b, total_b)));
}

RT_EXPORT int cudaMalloc(void **devPtr, size_t size) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    uint64_t addr = 0;
    rc = g_rt.cuMemAlloc_v2(&addr, size ? size : 4);
    if (rc != 0) return set_err(map_cu_err(rc));
    *devPtr = (void *)(uintptr_t)addr;
    return set_err(cudaSuccess);
}

RT_EXPORT int cudaFree(void *devPtr) {
    if (!devPtr) return set_err(cudaSuccess);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemFree_v2((uint64_t)(uintptr_t)devPtr)));
}

RT_EXPORT int cudaDeviceGetDefaultMemPool(void **memPool, int device) {
    if (!memPool) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuDeviceGetDefaultMemPool(memPool, device)));
}

RT_EXPORT int cudaMemPoolTrimTo(void *memPool, size_t minBytesToKeep) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemPoolTrimTo(memPool, minBytesToKeep)));
}

RT_EXPORT int cudaMemPoolSetAttribute(void *memPool, int attr, void *value) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemPoolSetAttribute(memPool, attr, value)));
}

RT_EXPORT int cudaMemPoolGetAttribute(void *memPool, int attr, void *value) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemPoolGetAttribute(memPool, attr, value)));
}

RT_EXPORT int cudaMallocAsync(void **devPtr, size_t size, void *hStream) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    uint64_t addr = 0;
    rc = g_rt.cuMemAllocAsync(&addr, size ? size : 4, hStream);
    if (rc != 0) return set_err(map_cu_err(rc));
    *devPtr = (void *)(uintptr_t)addr;
    return set_err(cudaSuccess);
}

RT_EXPORT int cudaFreeAsync(void *devPtr, void *hStream) {
    if (!devPtr) return set_err(cudaSuccess);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemFreeAsync((uint64_t)(uintptr_t)devPtr, hStream)));
}

RT_EXPORT int cudaHostAlloc(void **pHost, size_t size, unsigned int flags) {
    if (!pHost) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemHostAlloc(pHost, size, flags)));
}

RT_EXPORT int cudaMallocHost(void **ptr, size_t size) {
    return cudaHostAlloc(ptr, size, 0);
}

RT_EXPORT int cudaFreeHost(void *ptr) {
    if (!ptr) return set_err(cudaSuccess);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemFreeHost(ptr)));
}

static int resolve_memcpy_kind(const void *dst, const void *src, size_t count, int kind) {
    if (kind != cudaMemcpyDefault) return kind;
    int dst_dev = 0, src_dev = 0;
    if (g_rt.cuPointerIsDevice(&dst_dev, (uint64_t)(uintptr_t)dst, count) != 0 ||
        g_rt.cuPointerIsDevice(&src_dev, (uint64_t)(uintptr_t)src, count) != 0)
        return -1;
    if (dst_dev && src_dev) return cudaMemcpyDeviceToDevice;
    if (dst_dev && !src_dev) return cudaMemcpyHostToDevice;
    if (!dst_dev && src_dev) return cudaMemcpyDeviceToHost;
    return cudaMemcpyHostToHost;
}

RT_EXPORT int cudaMemcpy(void *dst, const void *src, size_t count, int kind) {
    if (!count) return set_err(cudaSuccess);
    if (!dst || !src) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;

    int eff = resolve_memcpy_kind(dst, src, count, kind);
    switch (eff) {
    case cudaMemcpyHostToHost:
        memcpy(dst, src, count);
        return set_err(cudaSuccess);
    case cudaMemcpyHostToDevice:
        return set_err(map_cu_err(g_rt.cuMemcpyHtoD_v2((uint64_t)(uintptr_t)dst, src, count)));
    case cudaMemcpyDeviceToHost:
        return set_err(map_cu_err(g_rt.cuMemcpyDtoH_v2(dst, (uint64_t)(uintptr_t)src, count)));
    case cudaMemcpyDeviceToDevice:
        return set_err(map_cu_err(g_rt.cuMemcpyDtoD_v2((uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)src, count)));
    default:
        return set_err(cudaErrorInvalidValue);
    }
}

RT_EXPORT int cudaMemcpyAsync(void *dst, const void *src, size_t count, int kind, void *stream) {
    if (!count) return set_err(cudaSuccess);
    if (!dst || !src) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;

    int eff = resolve_memcpy_kind(dst, src, count, kind);
    switch (eff) {
    case cudaMemcpyHostToHost:
        memcpy(dst, src, count);
        return set_err(cudaSuccess);
    case cudaMemcpyHostToDevice:
        return set_err(map_cu_err(g_rt.cuMemcpyHtoDAsync_v2((uint64_t)(uintptr_t)dst, src, count, stream)));
    case cudaMemcpyDeviceToHost:
        return set_err(map_cu_err(g_rt.cuMemcpyDtoHAsync_v2(dst, (uint64_t)(uintptr_t)src, count, stream)));
    case cudaMemcpyDeviceToDevice:
        return set_err(map_cu_err(g_rt.cuMemcpyDtoDAsync_v2((uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)src, count, stream)));
    default:
        return set_err(cudaErrorInvalidValue);
    }
}

RT_EXPORT int cudaMemset(void *devPtr, int value, size_t count) {
    if (!count) return set_err(cudaSuccess);
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemsetD8_v2((uint64_t)(uintptr_t)devPtr, (unsigned char)value, count)));
}

RT_EXPORT int cudaMemsetAsync(void *devPtr, int value, size_t count, void *stream) {
    if (!count) return set_err(cudaSuccess);
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuMemsetD8Async((uint64_t)(uintptr_t)devPtr, (unsigned char)value, count, stream)));
}

RT_EXPORT int cudaStreamCreate(void **pStream) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamCreate(pStream, 0)));
}

RT_EXPORT int cudaStreamCreateWithFlags(void **pStream, unsigned int flags) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamCreate(pStream, flags)));
}

RT_EXPORT int cudaStreamDestroy(void *stream) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamDestroy_v2(stream)));
}

RT_EXPORT int cudaStreamSynchronize(void *stream) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamSynchronize(stream)));
}

RT_EXPORT int cudaStreamWaitEvent(void *stream, void *event, unsigned int flags) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamWaitEvent(stream, event, flags)));
}

RT_EXPORT int cudaStreamBeginCapture(void *stream, unsigned int mode) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamBeginCapture_v2(stream, mode)));
}

RT_EXPORT int cudaStreamEndCapture(void *stream, void **pGraph) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamEndCapture(stream, pGraph)));
}

RT_EXPORT int cudaStreamIsCapturing(void *stream, int *pCaptureStatus) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuStreamIsCapturing(stream, pCaptureStatus)));
}

RT_EXPORT int cudaGraphInstantiate(void **pGraphExec, void *graph, void **pErrorNode, char *pLogBuffer, size_t bufferSize) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize)));
}

RT_EXPORT int cudaGraphInstantiateWithFlags(void **pGraphExec, void *graph, uint64_t flags) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuGraphInstantiateWithFlags(pGraphExec, graph, flags)));
}

RT_EXPORT int cudaGraphLaunch(void *graphExec, void *stream) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuGraphLaunch(graphExec, stream)));
}

RT_EXPORT int cudaGraphDestroy(void *graph) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuGraphDestroy(graph)));
}

RT_EXPORT int cudaGraphExecDestroy(void *graphExec) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuGraphExecDestroy(graphExec)));
}

RT_EXPORT int cudaEventCreate(void **event) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventCreate(event, 0)));
}

RT_EXPORT int cudaEventCreateWithFlags(void **event, unsigned int flags) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventCreate(event, flags)));
}

RT_EXPORT int cudaEventDestroy(void *event) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventDestroy_v2(event)));
}

RT_EXPORT int cudaEventRecord(void *event, void *stream) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventRecord(event, stream)));
}

RT_EXPORT int cudaEventSynchronize(void *event) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventSynchronize(event)));
}

RT_EXPORT int cudaEventElapsedTime(float *ms, void *start, void *end) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuEventElapsedTime(ms, start, end)));
}

RT_EXPORT int cudaDeviceSynchronize(void) {
    int rc = ensure_init();
    if (rc != cudaSuccess) return rc;
    return set_err(map_cu_err(g_rt.cuCtxSynchronize()));
}
#include "fatbin_v7.h"
#include "runtime_v7.h"
