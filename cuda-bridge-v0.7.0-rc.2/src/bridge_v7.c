/*
 * Arc-B580-CUDA-Bridge v0.7
 * High-throughput asynchronous Level Zero backend for CUDA Driver API subset.
 *
 * Additions over v0.5:
 *  1. CUDA 12 stream-ordered async memory pool:
 *     cuDeviceGetDefaultMemPool, cuMemPoolTrimTo, cuMemPoolSetAttribute,
 *     cuMemPoolGetAttribute, cuMemAllocAsync, cuMemFreeAsync.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ze_api.h"

#define EXPORT __declspec(dllexport) int WINAPI

#define DEVICE_ALLOC_LIMIT 2048
#define HOST_ALLOC_LIMIT   1024
#define POOL_LIMIT         256
#define MODULE_LIMIT       64
#define KERNEL_LIMIT       256
#define STREAM_LIMIT       64
#define EVENT_LIMIT        4096 /* Strata reserves 2x ring_cap plus DMA and stage events. */
#define GRAPH_LIMIT        64
#define MAX_KERNEL_ARGS    32
#define SPIRV_MAGIC        0x07230203u

enum {
    CUDA_SUCCESS               = 0,
    CUDA_ERROR_INVALID_VALUE   = 1,
    CUDA_ERROR_OUT_OF_MEMORY   = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_NO_DEVICE       = 100,
    CUDA_ERROR_INVALID_DEVICE  = 101,
    CUDA_ERROR_INVALID_IMAGE   = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_NOT_FOUND       = 500,
    CUDA_ERROR_NOT_READY       = 600,
    CUDA_ERROR_NOT_SUPPORTED   = 801,
    CUDA_ERROR_UNKNOWN         = 999
};

typedef struct {
    ze_result_t (ZE_APICALL *zeInit)(ze_init_flags_t);
    ze_result_t (ZE_APICALL *zeDriverGet)(uint32_t *, ze_driver_handle_t *);
    ze_result_t (ZE_APICALL *zeDriverGetProperties)(ze_driver_handle_t, ze_driver_properties_t *);
    ze_result_t (ZE_APICALL *zeDeviceGet)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *);
    ze_result_t (ZE_APICALL *zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t *);
    ze_result_t (ZE_APICALL *zeDeviceGetMemoryProperties)(ze_device_handle_t, uint32_t *, ze_device_memory_properties_t *);
    ze_result_t (ZE_APICALL *zeDeviceGetCommandQueueGroupProperties)(ze_device_handle_t, uint32_t *, ze_command_queue_group_properties_t *);
    ze_result_t (ZE_APICALL *zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t *, ze_context_handle_t *);
    ze_result_t (ZE_APICALL *zeContextDestroy)(ze_context_handle_t);
    ze_result_t (ZE_APICALL *zeCommandQueueCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_queue_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandQueueDestroy)(ze_command_queue_handle_t);
    ze_result_t (ZE_APICALL *zeCommandQueueExecuteCommandLists)(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t *, ze_fence_handle_t);
    ze_result_t (ZE_APICALL *zeCommandQueueSynchronize)(ze_command_queue_handle_t, uint64_t);
    ze_result_t (ZE_APICALL *zeCommandListCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t *, ze_command_list_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListCreateImmediate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_list_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListDestroy)(ze_command_list_handle_t);
    ze_result_t (ZE_APICALL *zeCommandListClose)(ze_command_list_handle_t);
    ze_result_t (ZE_APICALL *zeCommandListReset)(ze_command_list_handle_t);
    ze_result_t (ZE_APICALL *zeCommandListHostSynchronize)(ze_command_list_handle_t, uint64_t);
    ze_result_t (ZE_APICALL *zeCommandListAppendMemoryCopy)(ze_command_list_handle_t, void *, const void *, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListAppendMemoryFill)(ze_command_list_handle_t, void *, const void *, size_t, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListAppendWriteGlobalTimestamp)(ze_command_list_handle_t, uint64_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListAppendBarrier)(ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListAppendSignalEvent)(ze_command_list_handle_t, ze_event_handle_t);
    ze_result_t (ZE_APICALL *zeCommandListAppendWaitOnEvents)(ze_command_list_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeCommandListImmediateAppendCommandListsExp)(ze_command_list_handle_t, uint32_t, ze_command_list_handle_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeMemAllocDevice)(ze_context_handle_t, const ze_device_mem_alloc_desc_t *, size_t, size_t, ze_device_handle_t, void **);
    ze_result_t (ZE_APICALL *zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t *, size_t, size_t, void **);
    ze_result_t (ZE_APICALL *zeMemFree)(ze_context_handle_t, void *);
    ze_result_t (ZE_APICALL *zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t *, ze_module_handle_t *, ze_module_build_log_handle_t *);
    ze_result_t (ZE_APICALL *zeModuleDestroy)(ze_module_handle_t);
    ze_result_t (ZE_APICALL *zeModuleGetNativeBinary)(ze_module_handle_t, size_t *, uint8_t *);
    ze_result_t (ZE_APICALL *zeModuleBuildLogGetString)(ze_module_build_log_handle_t, size_t *, char *);
    ze_result_t (ZE_APICALL *zeModuleBuildLogDestroy)(ze_module_build_log_handle_t);
    ze_result_t (ZE_APICALL *zeKernelCreate)(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *);
    ze_result_t (ZE_APICALL *zeKernelDestroy)(ze_kernel_handle_t);
    ze_result_t (ZE_APICALL *zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t);
    ze_result_t (ZE_APICALL *zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void *);
    ze_result_t (ZE_APICALL *zeKernelSetIndirectAccess)(ze_kernel_handle_t, ze_kernel_indirect_access_flags_t);
    ze_result_t (ZE_APICALL *zeKernelGetProperties)(ze_kernel_handle_t, ze_kernel_properties_t *);
    ze_result_t (ZE_APICALL *zeEventPoolCreate)(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t, ze_device_handle_t *, ze_event_pool_handle_t *);
    ze_result_t (ZE_APICALL *zeEventPoolDestroy)(ze_event_pool_handle_t);
    ze_result_t (ZE_APICALL *zeEventCreate)(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *);
    ze_result_t (ZE_APICALL *zeEventDestroy)(ze_event_handle_t);
    ze_result_t (ZE_APICALL *zeEventHostSynchronize)(ze_event_handle_t, uint64_t);
    ze_result_t (ZE_APICALL *zeEventQueryStatus)(ze_event_handle_t);
    ze_result_t (ZE_APICALL *zeEventHostReset)(ze_event_handle_t);
} ZeTable;

typedef struct {
    int used;
    void *address;
    size_t size;
} AllocSlot;

typedef struct {
    int used;
    int in_use;
    uint64_t address;
    size_t size;
} PoolBlock;

typedef struct {
    int used;
    ze_module_handle_t handle;
    uint8_t *spirv_copy;
    size_t spirv_size;
    char entry[160];
    unsigned argc;
    uint8_t sizes[MAX_KERNEL_ARGS];
} ModuleSlot;

typedef struct {
    int used;
    ze_kernel_handle_t handle;
    ModuleSlot *owner;
    uint32_t num_args;
    uint8_t arg_sizes[MAX_KERNEL_ARGS];
    uint8_t args_parsed;
} KernelSlot;

typedef struct {
    ze_command_list_handle_t cmd;
    const volatile uint32_t *flag;
    uint32_t threshold;
} ArcHostStage;
typedef struct {
    int used;
    int refcount;
    ze_command_list_handle_t cmd;
    ArcHostStage stages[256];
    unsigned stage_count;
    uint64_t *kt;
    unsigned kn,kreps;
    unsigned char kid[4096];
    int capture_error;
    int in_order;
    uint32_t node_count;
    int closed;
    uint32_t ev_idx;
    ze_event_handle_t done_ev;
    int in_flight;
} GraphCmdList;

typedef struct {
    int used;
    GraphCmdList *cl;
} GraphSlot;

typedef struct {
    int used;
    GraphCmdList *cl;
} GraphExecSlot;

typedef struct {
    int capturing;
    unsigned mode;
    GraphCmdList *capture_cl;
} CaptureState;

typedef struct {
    int used;
    ze_command_list_handle_t cmd;
    int in_order;
    CaptureState cap;
} StreamSlot;

typedef struct {
    int used;
    uint32_t idx;
    ze_event_handle_t ze_ev;
    uint64_t *ts_ptr;
    int recorded;
} EventSlot;

static HMODULE g_loader = NULL;
static ZeTable g_ze;
static ze_driver_handle_t g_driver = NULL;
static ze_device_handle_t g_device = NULL;
static ze_context_handle_t g_context = NULL;
static ze_command_list_handle_t g_default_cmd = NULL;
static int g_default_in_order = 0;
static CaptureState g_default_capture = {0};

static ze_command_queue_handle_t g_graph_queue = NULL;
static int g_graph_queue_dirty = 0;
static int g_force_graph_queue = 0;

static uint32_t g_queue_ordinal = 0;
static uint32_t g_vendor_id = 0;
static uint32_t g_device_id = 0;
static uint32_t g_driver_ver = 0;
static uint64_t g_total_vram = 0;
static uint64_t g_timer_ns_per_tick = 1;
static uint32_t g_ts_valid_bits = 32;

static AllocSlot g_dev_allocs[DEVICE_ALLOC_LIMIT];
static AllocSlot g_host_allocs[HOST_ALLOC_LIMIT];
static PoolBlock g_pool_blocks[POOL_LIMIT];
static int g_default_pool = 1;
static uint64_t g_pool_release_threshold = 0;
static ModuleSlot g_modules[MODULE_LIMIT];
static KernelSlot g_kernels[KERNEL_LIMIT];
static StreamSlot g_streams[STREAM_LIMIT];
static GraphCmdList g_graph_cls[GRAPH_LIMIT * 2];
static GraphSlot g_graphs[GRAPH_LIMIT];
static GraphExecSlot g_graph_execs[GRAPH_LIMIT];

static ze_event_pool_handle_t g_event_pool = NULL;
static ze_event_pool_handle_t g_graph_ev_pool = NULL;
static uint64_t *g_ts_array = NULL;
static EventSlot g_events[EVENT_LIMIT];

/* Persistent staging buffer for synchronous unpinned transfers */
static void *g_staging = NULL;
static size_t g_staging_cap = 0;

EXPORT cuCtxSynchronize(void);

static int map_ze_result(ze_result_t status) {
    switch (status) {
    case ZE_RESULT_SUCCESS: return CUDA_SUCCESS;
    case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY:
    case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return CUDA_ERROR_OUT_OF_MEMORY;
    case ZE_RESULT_ERROR_INVALID_ARGUMENT:
    case ZE_RESULT_ERROR_INVALID_NULL_POINTER:
    case ZE_RESULT_ERROR_INVALID_SIZE: return CUDA_ERROR_INVALID_VALUE;
    case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return CUDA_ERROR_NOT_SUPPORTED;
    case ZE_RESULT_NOT_READY: return CUDA_ERROR_NOT_READY;
    default: return CUDA_ERROR_UNKNOWN;
    }
}

static int bind_ze_symbol(const char *name, void **out, int required) {
    FARPROC sym = GetProcAddress(g_loader, name);
    if (!sym) {
        if (required) {
            fprintf(stderr, "[arc_cuda_v7] missing Level Zero symbol: %s\n", name);
            return 0;
        }
        *out = NULL;
        return 1;
    }
    memcpy(out, &sym, sizeof(*out));
    return 1;
}

static int bind_all_ze_symbols(void) {
#define REQ(fn) if (!bind_ze_symbol(#fn, (void **)&g_ze.fn, 1)) return 0
#define OPT(fn) (void)bind_ze_symbol(#fn, (void **)&g_ze.fn, 0)
    REQ(zeInit);
    REQ(zeDriverGet);
    REQ(zeDriverGetProperties);
    REQ(zeDeviceGet);
    REQ(zeDeviceGetProperties);
    REQ(zeDeviceGetMemoryProperties);
    REQ(zeDeviceGetCommandQueueGroupProperties);
    REQ(zeContextCreate);
    REQ(zeContextDestroy);
    REQ(zeCommandQueueCreate);
    REQ(zeCommandQueueDestroy);
    REQ(zeCommandQueueExecuteCommandLists);
    REQ(zeCommandQueueSynchronize);
    REQ(zeCommandListCreate);
    REQ(zeCommandListCreateImmediate);
    REQ(zeCommandListDestroy);
    REQ(zeCommandListClose);
    REQ(zeCommandListReset);
    REQ(zeCommandListHostSynchronize);
    REQ(zeCommandListAppendMemoryCopy);
    REQ(zeCommandListAppendMemoryFill);
    REQ(zeCommandListAppendLaunchKernel);
    REQ(zeCommandListAppendWriteGlobalTimestamp);
    REQ(zeCommandListAppendBarrier);
    REQ(zeCommandListAppendSignalEvent);
    REQ(zeCommandListAppendWaitOnEvents);
    OPT(zeCommandListImmediateAppendCommandListsExp);
    REQ(zeMemAllocDevice);
    REQ(zeMemAllocHost);
    REQ(zeMemFree);
    REQ(zeModuleCreate);
    REQ(zeModuleDestroy);
    REQ(zeModuleGetNativeBinary);
    REQ(zeModuleBuildLogGetString);
    REQ(zeModuleBuildLogDestroy);
    REQ(zeKernelCreate);
    REQ(zeKernelDestroy);
    REQ(zeKernelSetGroupSize);
    REQ(zeKernelSetArgumentValue);
    REQ(zeKernelSetIndirectAccess);
    REQ(zeKernelGetProperties);
    REQ(zeEventPoolCreate);
    REQ(zeEventPoolDestroy);
    REQ(zeEventCreate);
    REQ(zeEventDestroy);
    REQ(zeEventHostSynchronize);
    REQ(zeEventQueryStatus);
    REQ(zeEventHostReset);
#undef REQ
#undef OPT
    return 1;
}

static ze_result_t create_async_imm_list(ze_command_list_handle_t *out, int *out_in_order) {
    ze_command_queue_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .pNext = NULL,
        .ordinal = g_queue_ordinal,
        .index = 0,
        .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        .priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL
    };
    ze_result_t st = g_ze.zeCommandListCreateImmediate(g_context, g_device, &desc, out);
    if (st == ZE_RESULT_SUCCESS) {
        *out_in_order = 1;
        return st;
    }
    desc.flags = 0;
    *out_in_order = 0;
    return g_ze.zeCommandListCreateImmediate(g_context, g_device, &desc, out);
}

static ze_result_t create_async_regular_queue(ze_command_queue_handle_t *out) {
    ze_command_queue_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .pNext = NULL,
        .ordinal = g_queue_ordinal,
        .index = 0,
        .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        .priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL
    };
    ze_result_t st = g_ze.zeCommandQueueCreate(g_context, g_device, &desc, out);
    if (st == ZE_RESULT_SUCCESS) return st;
    desc.flags = 0;
    return g_ze.zeCommandQueueCreate(g_context, g_device, &desc, out);
}

static ze_result_t create_regular_cmd_list(ze_command_list_handle_t *out, int *out_in_order) {
    ze_command_list_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
        .pNext = NULL,
        .commandQueueGroupOrdinal = g_queue_ordinal,
        .flags = ZE_COMMAND_LIST_FLAG_IN_ORDER
    };
    ze_result_t st = g_ze.zeCommandListCreate(g_context, g_device, &desc, out);
    if (st == ZE_RESULT_SUCCESS) {
        *out_in_order = 1;
        return st;
    }
    desc.flags = 0;
    *out_in_order = 0;
    return g_ze.zeCommandListCreate(g_context, g_device, &desc, out);
}

static GraphCmdList *graph_cl_alloc(void) {
    for (uint32_t i = 0; i < (uint32_t)(GRAPH_LIMIT * 2); ++i) {
        if (!g_graph_cls[i].used) {
            memset(&g_graph_cls[i], 0, sizeof(g_graph_cls[i]));
            g_graph_cls[i].used = 1;
            g_graph_cls[i].refcount = 1;
            g_graph_cls[i].ev_idx = i;
            if (g_graph_ev_pool) {
                ze_event_desc_t ed = {
                    .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                    .pNext = NULL,
                    .index = i,
                    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                    .wait = ZE_EVENT_SCOPE_FLAG_HOST
                };
                if (g_ze.zeEventCreate(g_graph_ev_pool, &ed, &g_graph_cls[i].done_ev) != ZE_RESULT_SUCCESS) {
                    g_graph_cls[i].done_ev = NULL;
                }
            }
            return &g_graph_cls[i];
        }
    }
    return NULL;
}

static HANDLE arc_worker;
static SRWLOCK arc_worker_lock=SRWLOCK_INIT;
static int arc_join_worker(DWORD limit){
    AcquireSRWLockExclusive(&arc_worker_lock);
    DWORD rc=0;
    if(arc_worker){
        DWORD st=WaitForSingleObject(arc_worker,limit);
        if(st==WAIT_OBJECT_0){
            if(!GetExitCodeThread(arc_worker,&rc))rc=999;
            CloseHandle(arc_worker);
            arc_worker=NULL;
        }else rc=st==WAIT_TIMEOUT?CUDA_ERROR_NOT_READY:999;
    }
    ReleaseSRWLockExclusive(&arc_worker_lock);
    return (int)rc;
}
static int sync_graph_queue_if_dirty(void) {
    int pending=arc_join_worker(INFINITE);
    if(pending)return pending;
    if (g_graph_queue_dirty && g_graph_queue) {
        ze_result_t st = g_ze.zeCommandQueueSynchronize(g_graph_queue, UINT64_MAX);
        g_graph_queue_dirty = 0;
        if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    }
    return CUDA_SUCCESS;
}

static void graph_cl_release(GraphCmdList *cl) {
    if (!cl || !cl->used) return;
    cl->refcount -= 1;
    if (cl->refcount <= 0) {
        (void)sync_graph_queue_if_dirty();
        if (cl->in_flight && cl->done_ev) {
            g_ze.zeEventHostSynchronize(cl->done_ev, UINT64_MAX);
            cl->in_flight = 0;
        }
        if (cl->done_ev) {
            g_ze.zeEventDestroy(cl->done_ev);
            cl->done_ev = NULL;
        }
        for(unsigned j=0;j<cl->stage_count;j++)g_ze.zeCommandListDestroy(cl->stages[j].cmd);
        if (cl->cmd) {
            g_ze.zeCommandListDestroy(cl->cmd);
            cl->cmd = NULL;
        }
        if(cl->kt){g_ze.zeMemFree(g_context,cl->kt);cl->kt=NULL;}
        cl->used = 0;
        cl->refcount = 0;
        cl->closed = 0;
    }
}

static CaptureState *resolve_capture_state(void *hStream, int *ok) {
    *ok = 1;
    if (!hStream) return &g_default_capture;
    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used && hStream == &g_streams[i]) {
            return &g_streams[i].cap;
        }
    }
    *ok = 0;
    return NULL;
}

static ze_command_list_handle_t resolve_imm_stream(void *hStream, int *ok, int *in_order) {
    *ok = 1;
    if (!hStream) {
        if (in_order) *in_order = g_default_in_order;
        return g_default_cmd;
    }
    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used && hStream == &g_streams[i]) {
            if (in_order) *in_order = g_streams[i].in_order;
            return g_streams[i].cmd;
        }
    }
    *ok = 0;
    return NULL;
}

static ze_command_list_handle_t resolve_stream_ex(
    void *hStream, int *ok, int *in_order, int *is_capturing, GraphCmdList **out_cl
) {
    *ok = 1;
    if (is_capturing) *is_capturing = 0;
    if (out_cl) *out_cl = NULL;

    if (!hStream) {
        if (g_default_capture.capturing && g_default_capture.capture_cl) {
            if (is_capturing) *is_capturing = 1;
            if (out_cl) *out_cl = g_default_capture.capture_cl;
            if (in_order) *in_order = g_default_capture.capture_cl->in_order;
            return g_default_capture.capture_cl->cmd;
        }
        if (in_order) *in_order = g_default_in_order;
        return g_default_cmd;
    }

    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used && hStream == &g_streams[i]) {
            if (g_streams[i].cap.capturing && g_streams[i].cap.capture_cl) {
                if (is_capturing) *is_capturing = 1;
                if (out_cl) *out_cl = g_streams[i].cap.capture_cl;
                if (in_order) *in_order = g_streams[i].cap.capture_cl->in_order;
                return g_streams[i].cap.capture_cl->cmd;
            }
            if (in_order) *in_order = g_streams[i].in_order;
            return g_streams[i].cmd;
        }
    }
    *ok = 0;
    return NULL;
}

static void post_append_capture_step(GraphCmdList *cl) {
    if (!cl) return;
    cl->node_count += 1;
    if (!cl->in_order) {
        g_ze.zeCommandListAppendBarrier(cl->cmd, NULL, 0, NULL);
    }
}

static int find_dev_slot(uint64_t addr) {
    for (int i = 0; i < DEVICE_ALLOC_LIMIT; ++i) {
        if (g_dev_allocs[i].used && (uint64_t)(uintptr_t)g_dev_allocs[i].address == addr)
            return i;
    }
    return -1;
}

static int find_dev_range(uint64_t addr, size_t size) {
    if (!addr || addr + size < addr) return -1;
    for (int i = 0; i < DEVICE_ALLOC_LIMIT; ++i) {
        if (!g_dev_allocs[i].used) continue;
        uint64_t base = (uint64_t)(uintptr_t)g_dev_allocs[i].address;
        uint64_t end = base + (uint64_t)g_dev_allocs[i].size;
        if (addr >= base && addr + (uint64_t)size <= end)
            return i;
    }
    return -1;
}

static int is_pinned_host_ptr(const void *ptr, size_t size) {
    uintptr_t p = (uintptr_t)ptr;
    for (int i = 0; i < HOST_ALLOC_LIMIT; ++i) {
        if (!g_host_allocs[i].used) continue;
        uintptr_t base = (uintptr_t)g_host_allocs[i].address;
        uintptr_t end = base + g_host_allocs[i].size;
        if (p >= base && p + size <= end && p + size >= p)
            return 1;
    }
    return 0;
}

static int ensure_staging_capacity(size_t needed) {
    if (needed <= g_staging_cap && g_staging != NULL)
        return CUDA_SUCCESS;
    size_t new_cap = 4u * 1024u * 1024u;
    while (new_cap < needed) new_cap *= 2;
    if (g_staging) {
        g_ze.zeCommandListHostSynchronize(g_default_cmd, UINT64_MAX);
        g_ze.zeMemFree(g_context, g_staging);
        g_staging = NULL;
        g_staging_cap = 0;
    }
    ze_host_mem_alloc_desc_t hdesc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    ze_result_t st = g_ze.zeMemAllocHost(g_context, &hdesc, new_cap, 64, &g_staging);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    g_staging_cap = new_cap;
    return CUDA_SUCCESS;
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void build_cache_path(char *out, size_t out_cap, const void *spirv, size_t len, const char *flags) {
    uint64_t h = fnv1a_64(spirv, len);
    if (flags && flags[0]) {
        h ^= fnv1a_64(flags, strlen(flags)) + 0x9e3779b97f4a7c15ULL;
    }
    char dir[MAX_PATH];
    DWORD env_len = GetEnvironmentVariableA("ARC_CUDA_CACHE_DIR", dir, MAX_PATH);
    if (env_len == 0 || env_len >= MAX_PATH) {
        char tmp[MAX_PATH];
        DWORD tlen = GetTempPathA(MAX_PATH, tmp);
        if (tlen == 0 || tlen >= MAX_PATH - 32) {
            out[0] = '\0';
            return;
        }
        snprintf(dir, sizeof(dir), "%sarc_cuda_cache", tmp);
    }
    CreateDirectoryA(dir, NULL);
    snprintf(out, out_cap, "%s\\%016llx_%04x_%04x_%08x.bmgbin",
             dir, (unsigned long long)h, g_vendor_id & 0xFFFFu, g_device_id & 0xFFFFu, g_driver_ver);
}

static uint8_t *read_whole_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    *out_size = (size_t)sz;
    return buf;
}

static void write_whole_file(const char *path, const void *buf, size_t size) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(buf, 1, size, f);
    fclose(f);
}

static void infer_spirv_kernel_args(KernelSlot *ks, const char *kname) {
    ks->args_parsed = 0;
    if (!ks->owner || !ks->owner->spirv_copy || ks->owner->spirv_size < 20)
        return;

    const uint32_t *w = (const uint32_t *)ks->owner->spirv_copy;
    size_t nwords = ks->owner->spirv_size / 4;
    if (w[0] != SPIRV_MAGIC || nwords < 5) return;
    uint32_t bound = w[3];
    if (bound == 0 || bound > 65536) return;

    uint8_t *type_size = (uint8_t *)calloc(bound, 1);
    if (!type_size) return;

    uint32_t target_fn_id = 0;
    size_t pos = 5;
    while (pos < nwords) {
        uint32_t inst = w[pos];
        uint16_t op = (uint16_t)(inst & 0xFFFFu);
        uint16_t wc = (uint16_t)(inst >> 16);
        if (wc == 0 || pos + wc > nwords) break;

        if (op == 15 && wc >= 4) { /* OpEntryPoint */
            uint32_t fn_id = w[pos + 2];
            const char *ename = (const char *)&w[pos + 3];
            size_t max_chars = (size_t)(wc - 3) * 4;
            if (memchr(ename, '\0', max_chars) != NULL && strcmp(ename, kname) == 0) {
                target_fn_id = fn_id;
            }
        } else if (op == 21 && wc >= 4) { /* OpTypeInt */
            uint32_t tid = w[pos + 1];
            uint32_t bits = w[pos + 2];
            if (tid < bound) type_size[tid] = (uint8_t)((bits + 7) / 8);
        } else if (op == 22 && wc >= 3) { /* OpTypeFloat */
            uint32_t tid = w[pos + 1];
            uint32_t bits = w[pos + 2];
            if (tid < bound) type_size[tid] = (uint8_t)((bits + 7) / 8);
        } else if (op == 32 && wc >= 4) { /* OpTypePointer */
            uint32_t tid = w[pos + 1];
            if (tid < bound) type_size[tid] = 8;
        }
        pos += wc;
    }

    if (target_fn_id != 0) {
        pos = 5;
        int in_target_fn = 0;
        uint32_t argc = 0;
        while (pos < nwords) {
            uint32_t inst = w[pos];
            uint16_t op = (uint16_t)(inst & 0xFFFFu);
            uint16_t wc = (uint16_t)(inst >> 16);
            if (wc == 0 || pos + wc > nwords) break;

            if (op == 54 && wc >= 5) {
                in_target_fn = (w[pos + 2] == target_fn_id);
            } else if (in_target_fn && op == 55 && wc >= 3) {
                uint32_t ptype = w[pos + 1];
                uint8_t psz = (ptype < bound && type_size[ptype] > 0) ? type_size[ptype] : 8;
                if (argc < MAX_KERNEL_ARGS) {
                    ks->arg_sizes[argc++] = psz;
                }
            } else if (in_target_fn && op == 56) {
                break;
            }
            pos += wc;
        }
        if (argc > 0) {
            ks->num_args = argc;
            ks->args_parsed = 1;
        }
    }
    free(type_size);
}

static void log_module_build_log(ze_module_build_log_handle_t log) {
    if (!log) return;
    char msg[4096];
    size_t len = 0;
    if (g_ze.zeModuleBuildLogGetString(log, &len, NULL) == ZE_RESULT_SUCCESS &&
        len > 1 && len <= sizeof(msg) &&
        g_ze.zeModuleBuildLogGetString(log, &len, msg) == ZE_RESULT_SUCCESS) {
        fprintf(stderr, "[arc_cuda_v7] Level Zero module log: %.*s\n", (int)len, msg);
    }
    g_ze.zeModuleBuildLogDestroy(log);
}

/* ==================== CUDA Driver API Exports ==================== */

EXPORT cuInit(unsigned flags) {
    if (flags) return CUDA_ERROR_INVALID_VALUE;
    if (g_device) return CUDA_SUCCESS;

    if (!g_loader) {
        g_loader = LoadLibraryExW(L"ze_loader.dll", NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!g_loader) {
            fprintf(stderr, "[arc_cuda_v7] ze_loader.dll unavailable (%lu)\n", GetLastError());
            return CUDA_ERROR_NOT_INITIALIZED;
        }
    }
    if (!bind_all_ze_symbols()) return CUDA_ERROR_NOT_INITIALIZED;

    ze_result_t st = g_ze.zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    uint32_t driver_count = 32;
    ze_driver_handle_t drivers[32];
    st = g_ze.zeDriverGet(&driver_count, drivers);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    for (uint32_t d = 0; d < driver_count; ++d) {
        uint32_t device_count = 32;
        ze_device_handle_t devices[32];
        if (g_ze.zeDeviceGet(drivers[d], &device_count, devices) != ZE_RESULT_SUCCESS)
            continue;
        for (uint32_t i = 0; i < device_count; ++i) {
            ze_device_properties_t props = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
            if (g_ze.zeDeviceGetProperties(devices[i], &props) != ZE_RESULT_SUCCESS)
                continue;
            if (props.type != ZE_DEVICE_TYPE_GPU || props.vendorId != 0x8086 ||
                !strstr(props.name, "B580")) {
                continue;
            }
            uint32_t group_count = 32;
            ze_command_queue_group_properties_t groups[32];
            memset(groups, 0, sizeof(groups));
            for (uint32_t q = 0; q < group_count; ++q)
                groups[q].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
            if (g_ze.zeDeviceGetCommandQueueGroupProperties(devices[i], &group_count, groups) != ZE_RESULT_SUCCESS)
                continue;

            for (uint32_t q = 0; q < group_count; ++q) {
                if (!(groups[q].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
                    continue;
                g_device = devices[i];
                g_driver = drivers[d];
                g_queue_ordinal = q;
                g_vendor_id = props.vendorId;
                g_device_id = props.deviceId;
                g_timer_ns_per_tick = props.timerResolution ? props.timerResolution : 1;
                g_ts_valid_bits = props.timestampValidBits ? props.timestampValidBits : 32;

                ze_driver_properties_t dprops = { .stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES };
                if (g_ze.zeDriverGetProperties(g_driver, &dprops) == ZE_RESULT_SUCCESS)
                    g_driver_ver = dprops.driverVersion;

                uint32_t mcnt = 0;
                if (g_ze.zeDeviceGetMemoryProperties(g_device, &mcnt, NULL) == ZE_RESULT_SUCCESS && mcnt > 0) {
                    if (mcnt > 8) mcnt = 8;
                    ze_device_memory_properties_t mprops[8];
                    memset(mprops, 0, sizeof(mprops));
                    for (uint32_t m = 0; m < mcnt; ++m)
                        mprops[m].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                    if (g_ze.zeDeviceGetMemoryProperties(g_device, &mcnt, mprops) == ZE_RESULT_SUCCESS) {
                        uint64_t total = 0;
                        for (uint32_t m = 0; m < mcnt; ++m)
                            total += mprops[m].totalSize;
                        g_total_vram = total;
                    }
                }
                return CUDA_SUCCESS;
            }
        }
    }
    return CUDA_ERROR_NO_DEVICE;
}

EXPORT cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 12060;
    return CUDA_SUCCESS;
}

EXPORT cuDeviceGetCount(int *count) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    *count = 1;
    return CUDA_SUCCESS;
}

EXPORT cuDeviceGet(int *selected, int ordinal) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (!selected || ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *selected = 0;
    return CUDA_SUCCESS;
}

EXPORT cuDeviceGetName(char *name, int size, int selected) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (selected != 0 || !name || size < 1) return CUDA_ERROR_INVALID_VALUE;
    snprintf(name, (size_t)size, "Intel Arc B580 (CUDA bridge v0.7)");
    return CUDA_SUCCESS;
}

EXPORT cuDeviceTotalMem_v2(size_t *bytes, int selected) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (selected != 0 || !bytes) return CUDA_ERROR_INVALID_VALUE;
    *bytes = (size_t)g_total_vram;
    return CUDA_SUCCESS;
}

EXPORT cuDeviceGetAttribute(int *pi, int attrib, int dev) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (dev != 0 || !pi) return CUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
    case 75: *pi = 8; return CUDA_SUCCESS;
    case 76: *pi = 0; return CUDA_SUCCESS;
    case 16: *pi = 20; return CUDA_SUCCESS;
    case 10: *pi = 32; return CUDA_SUCCESS;
    case 1:  *pi = 1024; return CUDA_SUCCESS;
    default: *pi = 0; return CUDA_SUCCESS;
    }
}

EXPORT cuCtxCreate_v2(void **out, unsigned flags, int selected) {
    if (!g_device) return CUDA_ERROR_NOT_INITIALIZED;
    if (!out || flags || selected != 0) return CUDA_ERROR_INVALID_VALUE;
    if (g_context) return CUDA_ERROR_NOT_SUPPORTED;

    ze_context_desc_t cdesc = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC, .pNext = NULL, .flags = 0 };
    ze_result_t st = g_ze.zeContextCreate(g_driver, &cdesc, &g_context);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    st = create_async_imm_list(&g_default_cmd, &g_default_in_order);
    if (st != ZE_RESULT_SUCCESS) {
        g_ze.zeContextDestroy(g_context);
        g_context = NULL;
        return map_ze_result(st);
    }

    st = create_async_regular_queue(&g_graph_queue);
    if (st != ZE_RESULT_SUCCESS) {
        g_ze.zeCommandListDestroy(g_default_cmd);
        g_default_cmd = NULL;
        g_ze.zeContextDestroy(g_context);
        g_context = NULL;
        return map_ze_result(st);
    }
    g_graph_queue_dirty = 0;
    g_force_graph_queue = 0;
    {
        char gmode[32];
        DWORD glen = GetEnvironmentVariableA("ARC_CUDA_GRAPH_MODE", gmode, sizeof(gmode));
        if (glen > 0 && glen < sizeof(gmode) && strcmp(gmode, "queue") == 0)
            g_force_graph_queue = 1;
    }

    ze_event_pool_desc_t epd = {
        .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        .pNext = NULL,
        .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
        .count = EVENT_LIMIT
    };
    if (g_ze.zeEventPoolCreate(g_context, &epd, 1, &g_device, &g_event_pool) != ZE_RESULT_SUCCESS)
        g_event_pool = NULL;

    ze_event_pool_desc_t gepd = {
        .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        .pNext = NULL,
        .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
        .count = GRAPH_LIMIT * 2
    };
    if (g_ze.zeEventPoolCreate(g_context, &gepd, 1, &g_device, &g_graph_ev_pool) != ZE_RESULT_SUCCESS)
        g_graph_ev_pool = NULL;

    ze_host_mem_alloc_desc_t hdesc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    if (g_ze.zeMemAllocHost(g_context, &hdesc, EVENT_LIMIT * sizeof(uint64_t), 64, (void **)&g_ts_array) != ZE_RESULT_SUCCESS)
        g_ts_array = NULL;

    memset(g_dev_allocs, 0, sizeof(g_dev_allocs));
    memset(g_host_allocs, 0, sizeof(g_host_allocs));
    memset(g_pool_blocks, 0, sizeof(g_pool_blocks));
    g_pool_release_threshold = 0;
    memset(g_modules, 0, sizeof(g_modules));
    memset(g_kernels, 0, sizeof(g_kernels));
    memset(g_streams, 0, sizeof(g_streams));
    memset(&g_default_capture, 0, sizeof(g_default_capture));
    memset(g_graph_cls, 0, sizeof(g_graph_cls));
    memset(g_graphs, 0, sizeof(g_graphs));
    memset(g_graph_execs, 0, sizeof(g_graph_execs));
    memset(g_events, 0, sizeof(g_events));
    g_staging = NULL;
    g_staging_cap = 0;

    *out = g_context;
    return CUDA_SUCCESS;
}

static void release_gr(void);
EXPORT cuCtxDestroy_v2(void *handle) {
    if (!g_context || handle != g_context) return CUDA_ERROR_INVALID_CONTEXT;

    (void)sync_graph_queue_if_dirty();
    g_ze.zeCommandListHostSynchronize(g_default_cmd, UINT64_MAX);
    if (g_default_capture.capture_cl) {
        graph_cl_release(g_default_capture.capture_cl);
        memset(&g_default_capture, 0, sizeof(g_default_capture));
    }

    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used) {
            if (g_streams[i].cap.capture_cl) {
                graph_cl_release(g_streams[i].cap.capture_cl);
                g_streams[i].cap.capture_cl = NULL;
            }
            if (g_streams[i].cmd) {
                g_ze.zeCommandListHostSynchronize(g_streams[i].cmd, UINT64_MAX);
                g_ze.zeCommandListDestroy(g_streams[i].cmd);
            }
            g_streams[i].used = 0;
        }
    }
    for (int i = 0; i < GRAPH_LIMIT; ++i) {
        if (g_graphs[i].used) {
            graph_cl_release(g_graphs[i].cl);
            g_graphs[i].used = 0;
            g_graphs[i].cl = NULL;
        }
        if (g_graph_execs[i].used) {
            graph_cl_release(g_graph_execs[i].cl);
            g_graph_execs[i].used = 0;
            g_graph_execs[i].cl = NULL;
        }
    }
    for (int i = 0; i < GRAPH_LIMIT * 2; ++i) {
        if (g_graph_cls[i].used) {
            if (g_graph_cls[i].in_flight == 2 && g_graph_cls[i].done_ev) {
                g_ze.zeEventHostSynchronize(g_graph_cls[i].done_ev, UINT64_MAX);
            }
            if (g_graph_cls[i].done_ev) {
                g_ze.zeEventDestroy(g_graph_cls[i].done_ev);
                g_graph_cls[i].done_ev = NULL;
            }
            for(unsigned j=0;j<g_graph_cls[i].stage_count;j++)g_ze.zeCommandListDestroy(g_graph_cls[i].stages[j].cmd);
            if (g_graph_cls[i].cmd) g_ze.zeCommandListDestroy(g_graph_cls[i].cmd);
            if(g_graph_cls[i].kt){g_ze.zeMemFree(g_context,g_graph_cls[i].kt);g_graph_cls[i].kt=NULL;}
            g_graph_cls[i].used = 0;
            g_graph_cls[i].cmd = NULL;
            g_graph_cls[i].in_flight = 0;
        }
    }
    if (g_graph_ev_pool) {
        g_ze.zeEventPoolDestroy(g_graph_ev_pool);
        g_graph_ev_pool = NULL;
    }
    if (g_graph_queue) {
        g_ze.zeCommandQueueDestroy(g_graph_queue);
        g_graph_queue = NULL;
    }

    release_gr();
    if (g_staging) { g_ze.zeMemFree(g_context, g_staging); g_staging = NULL; g_staging_cap = 0; }

    for (int i = 0; i < EVENT_LIMIT; ++i) {
        if (g_events[i].used && g_events[i].ze_ev) {
            g_ze.zeEventDestroy(g_events[i].ze_ev);
            g_events[i].used = 0;
        }
    }
    if (g_event_pool) { g_ze.zeEventPoolDestroy(g_event_pool); g_event_pool = NULL; }
    if (g_ts_array) { g_ze.zeMemFree(g_context, g_ts_array); g_ts_array = NULL; }

    for (int i = 0; i < KERNEL_LIMIT; ++i) {
        if (g_kernels[i].used && g_kernels[i].handle) {
            g_ze.zeKernelDestroy(g_kernels[i].handle);
            g_kernels[i].used = 0;
        }
    }
    for (int i = 0; i < MODULE_LIMIT; ++i) {
        if (g_modules[i].used) {
            if (g_modules[i].handle) g_ze.zeModuleDestroy(g_modules[i].handle);
            free(g_modules[i].spirv_copy);
            g_modules[i].used = 0;
        }
    }
    for (int i = 0; i < DEVICE_ALLOC_LIMIT; ++i) {
        if (g_dev_allocs[i].used && g_dev_allocs[i].address) {
            g_ze.zeMemFree(g_context, g_dev_allocs[i].address);
            g_dev_allocs[i].used = 0;
        }
    }
    for (int i = 0; i < HOST_ALLOC_LIMIT; ++i) {
        if (g_host_allocs[i].used && g_host_allocs[i].address) {
            g_ze.zeMemFree(g_context, g_host_allocs[i].address);
            g_host_allocs[i].used = 0;
        }
    }

    g_ze.zeCommandListDestroy(g_default_cmd);
    g_default_cmd = NULL;
    ze_result_t st = g_ze.zeContextDestroy(g_context);
    g_context = NULL;
    return map_ze_result(st);
}

EXPORT cuCtxSynchronize(void) {
    if (!g_context || !g_default_cmd) return CUDA_ERROR_INVALID_CONTEXT;
    if (g_default_capture.capturing) return CUDA_ERROR_NOT_SUPPORTED;
    int rc = sync_graph_queue_if_dirty();
    if (rc != CUDA_SUCCESS) return rc;
    ze_result_t st = g_ze.zeCommandListHostSynchronize(g_default_cmd, UINT64_MAX);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used && g_streams[i].cmd) {
            st = g_ze.zeCommandListHostSynchronize(g_streams[i].cmd, UINT64_MAX);
            if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
        }
    }
    return CUDA_SUCCESS;
}

/* ==================== Streams, Events & CUDA Graphs ==================== */

EXPORT cuStreamCreate(void **phStream, unsigned Flags) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    (void)Flags;
    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (!g_streams[i].used) {
            ze_command_list_handle_t cmd = NULL;
            int in_order = 0;
            ze_result_t st = create_async_imm_list(&cmd, &in_order);
            if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
            g_streams[i].used = 1;
            g_streams[i].cmd = cmd;
            g_streams[i].in_order = in_order;
            memset(&g_streams[i].cap, 0, sizeof(g_streams[i].cap));
            *phStream = &g_streams[i];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT arcIsPinned(const void *p){return is_pinned_host_ptr(p,1);}
EXPORT arcStreamQuery(void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    int ok=0;
    CaptureState *cap=resolve_capture_state(stream,&ok);
    if(!ok)return CUDA_ERROR_INVALID_VALUE;
    if(cap->capturing)return CUDA_ERROR_NOT_SUPPORTED;
    if(g_graph_queue_dirty)return CUDA_ERROR_NOT_READY;
    int pending=arc_join_worker(0);
    if(pending)return pending;
    ze_command_list_handle_t cmd=resolve_imm_stream(stream,&ok,NULL);
    if(!ok)return CUDA_ERROR_INVALID_VALUE;
    return map_ze_result(g_ze.zeCommandListHostSynchronize(cmd,0));
}
EXPORT cuStreamSynchronize(void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (cap->capturing) return CUDA_ERROR_NOT_SUPPORTED;
    int rc = sync_graph_queue_if_dirty();
    if (rc != CUDA_SUCCESS) return rc;
    ze_command_list_handle_t cmd = resolve_imm_stream(hStream, &ok, NULL);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    return map_ze_result(g_ze.zeCommandListHostSynchronize(cmd, UINT64_MAX));
}

EXPORT cuStreamDestroy_v2(void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!hStream) return CUDA_ERROR_INVALID_VALUE;
    for (int i = 0; i < STREAM_LIMIT; ++i) {
        if (g_streams[i].used && hStream == &g_streams[i]) {
            if (g_streams[i].cap.capture_cl) {
                graph_cl_release(g_streams[i].cap.capture_cl);
                memset(&g_streams[i].cap, 0, sizeof(g_streams[i].cap));
            }
            (void)sync_graph_queue_if_dirty();
            g_ze.zeCommandListHostSynchronize(g_streams[i].cmd, UINT64_MAX);
            ze_result_t st = g_ze.zeCommandListDestroy(g_streams[i].cmd);
            g_streams[i].used = 0;
            g_streams[i].cmd = NULL;
            return map_ze_result(st);
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT cuStreamDestroy(void *hStream) {
    return cuStreamDestroy_v2(hStream);
}

EXPORT cuEventCreate(void **phEvent, unsigned Flags) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    (void)Flags;
    if (!g_event_pool || !g_ts_array) return CUDA_ERROR_NOT_SUPPORTED;
    for (uint32_t i = 0; i < EVENT_LIMIT; ++i) {
        if (!g_events[i].used) {
            ze_event_desc_t ed = {
                .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                .pNext = NULL,
                .index = i,
                .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                .wait = ZE_EVENT_SCOPE_FLAG_HOST
            };
            ze_event_handle_t ev = NULL;
            ze_result_t st = g_ze.zeEventCreate(g_event_pool, &ed, &ev);
            if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
            g_events[i].used = 1;
            g_events[i].idx = i;
            g_events[i].ze_ev = ev;
            g_events[i].ts_ptr = &g_ts_array[i];
            g_events[i].recorded = 0;
            *phEvent = &g_events[i];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT cuEventRecord(void *hEvent, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    EventSlot *ev = (EventSlot *)hEvent;
    if (!ev || ev < g_events || ev >= g_events + EVENT_LIMIT || !ev->used)
        return CUDA_ERROR_INVALID_VALUE;
    int ok = 0, is_capturing = 0;
    ze_command_list_handle_t cmd = resolve_stream_ex(hStream, &ok, NULL, &is_capturing, NULL);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (is_capturing) return CUDA_ERROR_NOT_SUPPORTED;
    int rc = sync_graph_queue_if_dirty();
    if (rc != CUDA_SUCCESS) return rc;
    g_ze.zeEventHostReset(ev->ze_ev);
    *ev->ts_ptr = 0;
    ze_result_t st = g_ze.zeCommandListAppendWriteGlobalTimestamp(cmd, ev->ts_ptr, ev->ze_ev, 0, NULL);
    if (st == ZE_RESULT_SUCCESS) ev->recorded = 1;
    return map_ze_result(st);
}

EXPORT cuEventSynchronize(void *hEvent) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    EventSlot *ev = (EventSlot *)hEvent;
    if (!ev || ev < g_events || ev >= g_events + EVENT_LIMIT || !ev->used)
        return CUDA_ERROR_INVALID_VALUE;
    if (!ev->recorded) return CUDA_SUCCESS;
    return map_ze_result(g_ze.zeEventHostSynchronize(ev->ze_ev, UINT64_MAX));
}

EXPORT cuEventQuery(void *hEvent) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    EventSlot *ev = (EventSlot *)hEvent;
    if (!ev || ev < g_events || ev >= g_events + EVENT_LIMIT || !ev->used)
        return CUDA_ERROR_INVALID_VALUE;
    if (!ev->recorded) return CUDA_SUCCESS;
    return map_ze_result(g_ze.zeEventQueryStatus(ev->ze_ev));
}

EXPORT cuEventElapsedTime(float *pMilliseconds, void *hStart, void *hEnd) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    EventSlot *s = (EventSlot *)hStart;
    EventSlot *e = (EventSlot *)hEnd;
    if (!pMilliseconds || !s || !e || s < g_events || s >= g_events + EVENT_LIMIT ||
        e < g_events || e >= g_events + EVENT_LIMIT || !s->used || !e->used)
        return CUDA_ERROR_INVALID_VALUE;
    if (!s->recorded || !e->recorded) return CUDA_ERROR_NOT_READY;
    if (g_ze.zeEventQueryStatus(s->ze_ev) != ZE_RESULT_SUCCESS ||
        g_ze.zeEventQueryStatus(e->ze_ev) != ZE_RESULT_SUCCESS)
        return CUDA_ERROR_NOT_READY;

    uint64_t mask = (g_ts_valid_bits >= 64) ? ~0ULL : ((1ULL << g_ts_valid_bits) - 1ULL);
    uint64_t t0 = (*s->ts_ptr) & mask;
    uint64_t t1 = (*e->ts_ptr) & mask;
    uint64_t delta = (t1 >= t0) ? (t1 - t0) : ((mask - t0) + t1 + 1ULL);
    double ns = (double)delta * (double)g_timer_ns_per_tick;
    *pMilliseconds = (float)(ns / 1e6);
    return CUDA_SUCCESS;
}

EXPORT cuEventDestroy_v2(void *hEvent) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    EventSlot *ev = (EventSlot *)hEvent;
    if (!ev || ev < g_events || ev >= g_events + EVENT_LIMIT || !ev->used)
        return CUDA_ERROR_INVALID_VALUE;
    ze_result_t st = g_ze.zeEventDestroy(ev->ze_ev);
    ev->used = 0;
    ev->ze_ev = NULL;
    return map_ze_result(st);
}

EXPORT cuEventDestroy(void *hEvent) {
    return cuEventDestroy_v2(hEvent);
}

EXPORT cuStreamWaitEvent(void *hStream, void *hEvent, unsigned Flags) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    (void)Flags;
    EventSlot *ev = (EventSlot *)hEvent;
    if (!ev || ev < g_events || ev >= g_events + EVENT_LIMIT || !ev->used)
        return CUDA_ERROR_INVALID_VALUE;
    int ok = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(hStream, &ok, NULL, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    /* A wait before the event's first record has no pending work to join. */
    if (!ev->recorded) return CUDA_SUCCESS;
    if (is_capturing) return CUDA_ERROR_NOT_SUPPORTED;
    ze_result_t st = g_ze.zeCommandListAppendWaitOnEvents(cmd, 1, &ev->ze_ev);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    (void)cap_cl;
    return CUDA_SUCCESS;
}

EXPORT cuStreamBeginCapture_v2(void *hStream, unsigned mode) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (mode > 2) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (cap->capturing) return CUDA_ERROR_NOT_SUPPORTED;

    GraphCmdList *cl = graph_cl_alloc();
    if (!cl) return CUDA_ERROR_OUT_OF_MEMORY;

    int in_order = 0;
    ze_command_list_handle_t reg_cmd = NULL;
    ze_result_t st = create_regular_cmd_list(&reg_cmd, &in_order);
    if (st != ZE_RESULT_SUCCESS) {
        graph_cl_release(cl);
        return map_ze_result(st);
    }
    cl->cmd = reg_cmd;
    cl->in_order = in_order;
    if(in_order && getenv("ARC07_KTIME")){
        ze_host_mem_alloc_desc_t hdesc={.stype=ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
        void *ptr=NULL;
        if(g_ze.zeMemAllocHost(g_context,&hdesc,8192*sizeof(uint64_t),64,&ptr)==ZE_RESULT_SUCCESS)cl->kt=ptr;
    }
    cl->node_count = 0;
    cl->closed = 0;

    cap->capturing = 1;
    cap->mode = mode;
    cap->capture_cl = cl;
    return CUDA_SUCCESS;
}

EXPORT cuStreamBeginCapture(void *hStream, unsigned mode) {
    return cuStreamBeginCapture_v2(hStream, mode);
}

EXPORT cuStreamIsCapturing(void *hStream, int *captureStatus) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    *captureStatus = cap->capturing ? 1 : 0;
    return CUDA_SUCCESS;
}

#ifdef ARC_INTERNAL_DIAG
/* Diagnostic only: collect unresolved nodes, then reject the entire graph at EndCapture.
   Never install a partial graph and never defer any error outside capture. */
EXPORT arcRejectCapture(void *stream,int error){
    int ok=0;
    CaptureState *cap=resolve_capture_state(stream,&ok);
    if(!ok||!cap->capturing||!cap->capture_cl||!error)return 1;
    cap->capture_cl->capture_error=error;
    return 0;
}
#endif
EXPORT cuStreamEndCapture(void *hStream, void **phGraph) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (!cap->capturing || !cap->capture_cl) return CUDA_ERROR_INVALID_VALUE;

    GraphCmdList *cl = cap->capture_cl;
    cap->capturing = 0;
    cap->mode = 0;
    cap->capture_cl = NULL;

    if(cl->capture_error){
        int error=cl->capture_error;
        *phGraph=NULL;
        graph_cl_release(cl);
        fprintf(stderr,"[arc07] refusing incomplete graph (%d)\n",error);
        return error;
    }
    int gslot = -1;
    for (int i = 0; i < GRAPH_LIMIT; ++i) {
        if (!g_graphs[i].used) { gslot = i; break; }
    }
    if (gslot < 0) {
        graph_cl_release(cl);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    ze_result_t st = g_ze.zeCommandListClose(cl->cmd);
    if (st != ZE_RESULT_SUCCESS) {
        graph_cl_release(cl);
        return map_ze_result(st);
    }
    cl->closed = 1;
    g_graphs[gslot].used = 1;
    g_graphs[gslot].cl = cl;
    *phGraph = &g_graphs[gslot];
    return CUDA_SUCCESS;
}

EXPORT cuGraphInstantiateWithFlags(void **phGraphExec, void *hGraph, uint64_t flags) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    (void)flags;
    GraphSlot *gs = (GraphSlot *)hGraph;
    if (!phGraphExec || !gs || gs < g_graphs || gs >= g_graphs + GRAPH_LIMIT ||
        !gs->used || !gs->cl || !gs->cl->used || !gs->cl->closed)
        return CUDA_ERROR_INVALID_VALUE;

    for (int i = 0; i < GRAPH_LIMIT; ++i) {
        if (!g_graph_execs[i].used) {
            g_graph_execs[i].used = 1;
            g_graph_execs[i].cl = gs->cl;
            gs->cl->refcount += 1;
            *phGraphExec = &g_graph_execs[i];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT cuGraphInstantiate(void **phGraphExec, void *hGraph, void **phErrorNode, char *logBuffer, size_t bufferSize) {
    if (phErrorNode) *phErrorNode = NULL;
    if (logBuffer && bufferSize > 0) logBuffer[0] = '\0';
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0);
}

/* Wait for the pool from the host. Don't busy-loop inside a WDDM dispatch.
   Cuts are recorded at capture time, but the acquire must run on every replay. */
static int arc_wait_word(const volatile uint32_t *flag,uint32_t threshold){
    if(!is_pinned_host_ptr((const void*)flag,4))return 1;
    ULONGLONG start=GetTickCount64();
    while(__atomic_load_n(flag,__ATOMIC_ACQUIRE)<threshold){
        for(int i=0;i<256;i++){
            if(__atomic_load_n(flag,__ATOMIC_ACQUIRE)>=threshold)return 0;
            YieldProcessor();
        }
        if(GetTickCount64()-start>3000){
            fprintf(stderr,"[arc07] host flag timeout: have %u need %u\n",*flag,threshold);
            return 702;
        }
        SwitchToThread();
    }
    return 0;
}
static int arc_wait_capture(void *stream,uint64_t addr,uint32_t threshold){
    const volatile uint32_t *flag=(const volatile uint32_t*)(uintptr_t)addr;
    if((addr&3)||!is_pinned_host_ptr((void*)flag,4))return 1;
    int ok=0;
    CaptureState *cap=resolve_capture_state(stream,&ok);
    if(!ok)return 1;
    if(!cap->capturing){
        int rc=cuStreamSynchronize(stream);
        return rc?rc:arc_wait_word(flag,threshold);
    }
    GraphCmdList *cl=cap->capture_cl;
    if(!cl||cl->stage_count>=256)return 801;
    ze_command_list_handle_t next=NULL;
    int ordered=0;
    ze_result_t st=create_regular_cmd_list(&next,&ordered);
    if(st!=ZE_RESULT_SUCCESS)return map_ze_result(st);
    st=g_ze.zeCommandListClose(cl->cmd);
    if(st!=ZE_RESULT_SUCCESS){g_ze.zeCommandListDestroy(next);return map_ze_result(st);}
    cl->stages[cl->stage_count++]=(ArcHostStage){cl->cmd,flag,threshold};
    cl->cmd=next;cl->in_order=ordered;cl->node_count++;
    return 0;
}
/* Strata's launching thread itself services the doorbell, so the CUDA launch
   must return before waiting on its flags. Only the graph queue is touched. */
static void arc_report_times(GraphCmdList *cl);
static DWORD WINAPI arc_run_stages(void *param){
    GraphCmdList *cl=(GraphCmdList*)param;
    int profile=getenv("ARC07_PROFILE")!=NULL;
    LARGE_INTEGER a,b,c,f;
    long long gpu[4]={0},host[4]={0};
    if(profile)QueryPerformanceFrequency(&f);
    for(unsigned j=0;j<=cl->stage_count;j++){
        ArcHostStage *s=j<cl->stage_count?&cl->stages[j]:NULL;
        ze_command_list_handle_t cmd=s?s->cmd:cl->cmd;
        if(profile)QueryPerformanceCounter(&a);
        ze_result_t st=g_ze.zeCommandQueueExecuteCommandLists(g_graph_queue,1,&cmd,NULL);
        if(st!=ZE_RESULT_SUCCESS)return map_ze_result(st);
        st=g_ze.zeCommandQueueSynchronize(g_graph_queue,UINT64_MAX);
        if(st!=ZE_RESULT_SUCCESS)return map_ze_result(st);
        if(profile)QueryPerformanceCounter(&b);
        if(s){
            int rc=arc_wait_word(s->flag,s->threshold);
            if(rc)return rc;
        }
        if(profile){
            QueryPerformanceCounter(&c);
            int k=s?j%3:3;
            gpu[k]+=b.QuadPart-a.QuadPart;host[k]+=c.QuadPart-b.QuadPart;
        }
    }
    if(cl->kn)arc_report_times(cl);
    if(profile){
        double u=1000.0/f.QuadPart;
        fprintf(stderr,"[timing] %u %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n",cl->stage_count,
            gpu[0]*u,gpu[1]*u,gpu[2]*u,gpu[3]*u,host[0]*u,host[1]*u,host[2]*u);
    }
    return 0;
}
EXPORT cuGraphLaunch(void *hGraphExec, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    GraphExecSlot *ex = (GraphExecSlot *)hGraphExec;
    if (!ex || ex < g_graph_execs || ex >= g_graph_execs + GRAPH_LIMIT ||
        !ex->used || !ex->cl || !ex->cl->used || !ex->cl->closed)
        return CUDA_ERROR_INVALID_VALUE;

    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (cap->capturing) return CUDA_ERROR_NOT_SUPPORTED;

    ze_command_list_handle_t imm_cmd = resolve_imm_stream(hStream, &ok, NULL);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;

    if (ex->cl->node_count == 0) return CUDA_SUCCESS;
    int prior=arc_join_worker(INFINITE);
    if(prior)return prior;

    /* Ensure the same closed command list handle is never simultaneously in-flight twice. */
    if (ex->cl->in_flight == 2 && ex->cl->done_ev) {
        ze_result_t wst = g_ze.zeEventHostSynchronize(ex->cl->done_ev, UINT64_MAX);
        if (wst != ZE_RESULT_SUCCESS) return map_ze_result(wst);
        g_ze.zeEventHostReset(ex->cl->done_ev);
        ex->cl->in_flight = 0;
    } else if (ex->cl->in_flight == 1) {
        int rc = sync_graph_queue_if_dirty();
        if (rc != CUDA_SUCCESS) return rc;
        (void)g_ze.zeCommandListHostSynchronize(imm_cmd, UINT64_MAX);
        ex->cl->in_flight = 0;
    }

    if(ex->cl->stage_count){
        int rc=sync_graph_queue_if_dirty();
        if(rc)return rc;
        ze_result_t st=g_ze.zeCommandListHostSynchronize(imm_cmd,UINT64_MAX);
        if(st!=ZE_RESULT_SUCCESS)return map_ze_result(st);
        AcquireSRWLockExclusive(&arc_worker_lock);
        if(arc_worker){ReleaseSRWLockExclusive(&arc_worker_lock);return CUDA_ERROR_NOT_READY;}
        arc_worker=CreateThread(NULL,0,arc_run_stages,ex->cl,0,NULL);
        rc=arc_worker?0:CUDA_ERROR_OUT_OF_MEMORY;
        ReleaseSRWLockExclusive(&arc_worker_lock);
        return rc;
    }
    if (g_ze.zeCommandListImmediateAppendCommandListsExp && !g_force_graph_queue) {
        if (ex->cl->done_ev) g_ze.zeEventHostReset(ex->cl->done_ev);
        ze_result_t st = g_ze.zeCommandListImmediateAppendCommandListsExp(
            imm_cmd, 1, &ex->cl->cmd, ex->cl->done_ev, 0, NULL);
        if (st == ZE_RESULT_SUCCESS) {
            ex->cl->in_flight = ex->cl->done_ev ? 2 : 1;
            return CUDA_SUCCESS;
        }
        g_force_graph_queue = 1;
    }

    ze_result_t st = g_ze.zeCommandListHostSynchronize(imm_cmd, UINT64_MAX);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    st = g_ze.zeCommandQueueExecuteCommandLists(g_graph_queue, 1, &ex->cl->cmd, NULL);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    ex->cl->in_flight = 1;
    g_graph_queue_dirty = 1;
    return CUDA_SUCCESS;
}

EXPORT cuGraphDestroy(void *hGraph) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    GraphSlot *gs = (GraphSlot *)hGraph;
    if (!gs || gs < g_graphs || gs >= g_graphs + GRAPH_LIMIT || !gs->used)
        return CUDA_ERROR_INVALID_VALUE;
    graph_cl_release(gs->cl);
    gs->cl = NULL;
    gs->used = 0;
    return CUDA_SUCCESS;
}

EXPORT cuGraphExecDestroy(void *hGraphExec) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    GraphExecSlot *ex = (GraphExecSlot *)hGraphExec;
    if (!ex || ex < g_graph_execs || ex >= g_graph_execs + GRAPH_LIMIT || !ex->used)
        return CUDA_ERROR_INVALID_VALUE;
    graph_cl_release(ex->cl);
    ex->cl = NULL;
    ex->used = 0;
    return CUDA_SUCCESS;
}

/* ==================== Memory Management & Pipelined Transfers ==================== */

EXPORT cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    size_t used = 0;
    for (int i = 0; i < DEVICE_ALLOC_LIMIT; ++i) {
        if (g_dev_allocs[i].used) used += g_dev_allocs[i].size;
    }
    if (total_bytes) *total_bytes = (size_t)g_total_vram;
    if (free_bytes) *free_bytes = (g_total_vram > used) ? (size_t)(g_total_vram - used) : 0;
    return CUDA_SUCCESS;
}

EXPORT cuMemAlloc_v2(uint64_t *out, size_t size) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!out || !size) return CUDA_ERROR_INVALID_VALUE;
    /* Opt-in per-process guard for isolated compatibility probes. */
    const char *limit=getenv("ARC07_MAX_DEVICE_MIB");
    if(limit && *limit){
        size_t budget=(size_t)strtoul(limit,NULL,10)*1048576,used=0;
        for(int i=0;i<DEVICE_ALLOC_LIMIT;i++)
            if(g_dev_allocs[i].used)used+=g_dev_allocs[i].size;
        if(used>budget||size>budget-used){
            fprintf(stderr,"[arc07] device allocation guard (%zu + %zu > %zu)\n",used,size,budget);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }

    int slot = -1;
    for (int i = 0; i < DEVICE_ALLOC_LIMIT; ++i) {
        if (!g_dev_allocs[i].used) { slot = i; break; }
    }
    if (slot < 0) return CUDA_ERROR_OUT_OF_MEMORY;

    ze_device_mem_alloc_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        .pNext = NULL,
        .flags = 0,
        .ordinal = 0
    };
    void *address = NULL;
    ze_result_t st = g_ze.zeMemAllocDevice(g_context, &desc, size, 64, g_device, &address);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    g_dev_allocs[slot].used = 1;
    g_dev_allocs[slot].address = address;
    g_dev_allocs[slot].size = size;
    *out = (uint64_t)(uintptr_t)address;
    return CUDA_SUCCESS;
}

EXPORT cuMemFree_v2(uint64_t address) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    int slot = find_dev_slot(address);
    if (slot < 0) return CUDA_ERROR_INVALID_VALUE;
    (void)sync_graph_queue_if_dirty();
    ze_result_t st = g_ze.zeMemFree(g_context, g_dev_allocs[slot].address);
    g_dev_allocs[slot].used = 0;
    g_dev_allocs[slot].address = NULL;
    g_dev_allocs[slot].size = 0;
    for (int i = 0; i < POOL_LIMIT; ++i) {
        if (g_pool_blocks[i].used && g_pool_blocks[i].address == address) {
            g_pool_blocks[i].used = 0;
            g_pool_blocks[i].in_use = 0;
            g_pool_blocks[i].address = 0;
            g_pool_blocks[i].size = 0;
        }
    }
    return map_ze_result(st);
}

/* ==================== CUDA 12 Stream-Ordered Async Memory Pool ==================== */

EXPORT cuDeviceGetDefaultMemPool(void **poolOut, int dev) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!poolOut) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    *poolOut = &g_default_pool;
    return CUDA_SUCCESS;
}

EXPORT cuMemPoolSetAttribute(void *memPool, int attr, void *value) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (memPool != &g_default_pool || !value) return CUDA_ERROR_INVALID_VALUE;
    if (attr == 4) { /* cudaMemPoolAttrReleaseThreshold */
        uint64_t v = 0;
        memcpy(&v, value, sizeof(v));
        g_pool_release_threshold = v;
        return CUDA_SUCCESS;
    }
    return CUDA_SUCCESS;
}

EXPORT cuMemPoolGetAttribute(void *memPool, int attr, void *value) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (memPool != &g_default_pool || !value) return CUDA_ERROR_INVALID_VALUE;
    uint64_t out_val = 0;
    if (attr == 4) {
        out_val = g_pool_release_threshold;
    } else if (attr == 5 || attr == 6) { /* ReservedMemCurrent / High */
        for (int i = 0; i < POOL_LIMIT; ++i) {
            if (g_pool_blocks[i].used) out_val += (uint64_t)g_pool_blocks[i].size;
        }
    } else if (attr == 7 || attr == 8) { /* UsedMemCurrent / High */
        for (int i = 0; i < POOL_LIMIT; ++i) {
            if (g_pool_blocks[i].used && g_pool_blocks[i].in_use) out_val += (uint64_t)g_pool_blocks[i].size;
        }
    }
    memcpy(value, &out_val, sizeof(out_val));
    return CUDA_SUCCESS;
}

EXPORT cuMemPoolTrimTo(void *memPool, size_t minBytesToKeep) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (memPool != &g_default_pool) return CUDA_ERROR_INVALID_VALUE;
    (void)sync_graph_queue_if_dirty();
    g_ze.zeCommandListHostSynchronize(g_default_cmd, UINT64_MAX);

    size_t cached_bytes = 0;
    for (int i = 0; i < POOL_LIMIT; ++i) {
        if (g_pool_blocks[i].used && !g_pool_blocks[i].in_use) {
            cached_bytes += g_pool_blocks[i].size;
        }
    }
    while (cached_bytes > minBytesToKeep) {
        int victim = -1;
        size_t max_sz = 0;
        for (int i = 0; i < POOL_LIMIT; ++i) {
            if (g_pool_blocks[i].used && !g_pool_blocks[i].in_use && g_pool_blocks[i].size >= max_sz) {
                max_sz = g_pool_blocks[i].size;
                victim = i;
            }
        }
        if (victim < 0) break;
        uint64_t addr = g_pool_blocks[victim].address;
        size_t sz = g_pool_blocks[victim].size;
        g_pool_blocks[victim].used = 0;
        g_pool_blocks[victim].address = 0;
        g_pool_blocks[victim].size = 0;
        (void)cuMemFree_v2(addr);
        cached_bytes = (cached_bytes > sz) ? (cached_bytes - sz) : 0;
    }
    return CUDA_SUCCESS;
}

EXPORT cuMemAllocAsync(uint64_t *dptr, size_t bytesize, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!dptr || !bytesize) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (cap->capturing) return CUDA_ERROR_NOT_SUPPORTED;

    int best = -1;
    size_t best_sz = SIZE_MAX;
    for (int i = 0; i < POOL_LIMIT; ++i) {
        if (g_pool_blocks[i].used && !g_pool_blocks[i].in_use &&
            g_pool_blocks[i].size >= bytesize && g_pool_blocks[i].size <= bytesize * 2u) {
            if (g_pool_blocks[i].size < best_sz) {
                best_sz = g_pool_blocks[i].size;
                best = i;
            }
        }
    }
    if (best >= 0) {
        g_pool_blocks[best].in_use = 1;
        *dptr = g_pool_blocks[best].address;
        return CUDA_SUCCESS;
    }

    uint64_t addr = 0;
    int rc = cuMemAlloc_v2(&addr, bytesize);
    if (rc != CUDA_SUCCESS) return rc;
    for (int i = 0; i < POOL_LIMIT; ++i) {
        if (!g_pool_blocks[i].used) {
            g_pool_blocks[i].used = 1;
            g_pool_blocks[i].in_use = 1;
            g_pool_blocks[i].address = addr;
            g_pool_blocks[i].size = bytesize;
            break;
        }
    }
    *dptr = addr;
    return CUDA_SUCCESS;
}

EXPORT cuMemFreeAsync(uint64_t dptr, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!dptr) return CUDA_SUCCESS;
    int ok = 0;
    CaptureState *cap = resolve_capture_state(hStream, &ok);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (cap->capturing) return CUDA_ERROR_NOT_SUPPORTED;

    for (int i = 0; i < POOL_LIMIT; ++i) {
        if (g_pool_blocks[i].used && g_pool_blocks[i].address == dptr) {
            g_pool_blocks[i].in_use = 0;
            return CUDA_SUCCESS;
        }
    }
    return cuMemFree_v2(dptr);
}

EXPORT cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!pp || !bytesize) return CUDA_ERROR_INVALID_VALUE;
    (void)Flags;
    int slot = -1;
    for (int i = 0; i < HOST_ALLOC_LIMIT; ++i) {
        if (!g_host_allocs[i].used) { slot = i; break; }
    }
    if (slot < 0) return CUDA_ERROR_OUT_OF_MEMORY;

    ze_host_mem_alloc_desc_t hdesc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    void *ptr = NULL;
    ze_result_t st = g_ze.zeMemAllocHost(g_context, &hdesc, bytesize, 64, &ptr);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    g_host_allocs[slot].used = 1;
    g_host_allocs[slot].address = ptr;
    g_host_allocs[slot].size = bytesize;
    *pp = ptr;
    return CUDA_SUCCESS;
}

EXPORT cuMemFreeHost(void *p) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!p) return CUDA_SUCCESS;
    for (int i = 0; i < HOST_ALLOC_LIMIT; ++i) {
        if (g_host_allocs[i].used && g_host_allocs[i].address == p) {
            (void)sync_graph_queue_if_dirty();
            ze_result_t st = g_ze.zeMemFree(g_context, p);
            g_host_allocs[i].used = 0;
            g_host_allocs[i].address = NULL;
            g_host_allocs[i].size = 0;
            return map_ze_result(st);
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static int copy_buffer(uint64_t dev_addr, void *host_ptr, size_t size, int upload, void *hStream, int sync_after) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!host_ptr || !size || find_dev_range(dev_addr, size) < 0)
        return CUDA_ERROR_INVALID_VALUE;

    int ok = 0, in_order = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(hStream, &ok, &in_order, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;

    if (!is_capturing) {
        int rc = sync_graph_queue_if_dirty();
        if (rc != CUDA_SUCCESS) return rc;
    }

    void *gpu = (void *)(uintptr_t)dev_addr;

    /* Zero-copy direct DMA fast path for cuMemHostAlloc pointers */
    if (is_pinned_host_ptr(host_ptr, size)) {
        if (is_capturing && sync_after) return CUDA_ERROR_NOT_SUPPORTED;
        ze_result_t st = g_ze.zeCommandListAppendMemoryCopy(
            cmd, upload ? gpu : host_ptr, upload ? host_ptr : gpu, size, NULL, 0, NULL);
        if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
        if (is_capturing) {
            post_append_capture_step(cap_cl);
            return CUDA_SUCCESS;
        }
        if (sync_after) {
            st = g_ze.zeCommandListHostSynchronize(cmd, UINT64_MAX);
            if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
        }
        return CUDA_SUCCESS;
    }

    if (is_capturing) return CUDA_ERROR_NOT_SUPPORTED;
    (void)in_order;

    int rc = ensure_staging_capacity(size);
    if (rc != CUDA_SUCCESS) return rc;

    ze_result_t st = g_ze.zeCommandListHostSynchronize(cmd, UINT64_MAX);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    if (upload) memcpy(g_staging, host_ptr, size);
    st = g_ze.zeCommandListAppendMemoryCopy(
        cmd, upload ? gpu : g_staging, upload ? g_staging : gpu, size, NULL, 0, NULL);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    st = g_ze.zeCommandListHostSynchronize(cmd, UINT64_MAX);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    if (!upload) memcpy(host_ptr, g_staging, size);
    return CUDA_SUCCESS;
}

EXPORT cuMemcpyHtoD_v2(uint64_t dest, const void *src, size_t size) {
    return copy_buffer(dest, (void *)src, size, 1, NULL, 1);
}

EXPORT cuMemcpyDtoH_v2(void *dest, uint64_t src, size_t size) {
    return copy_buffer(src, dest, size, 0, NULL, 1);
}

EXPORT cuMemcpyHtoDAsync_v2(uint64_t dest, const void *src, size_t size, void *hStream) {
    return copy_buffer(dest, (void *)src, size, 1, hStream, 0);
}

EXPORT cuMemcpyDtoHAsync_v2(void *dest, uint64_t src, size_t size, void *hStream) {
    return copy_buffer(src, dest, size, 0, hStream, 0);
}

EXPORT cuMemcpyDtoDAsync_v2(uint64_t dstDevice, uint64_t srcDevice, size_t ByteCount, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!ByteCount || find_dev_range(dstDevice, ByteCount) < 0 || find_dev_range(srcDevice, ByteCount) < 0)
        return CUDA_ERROR_INVALID_VALUE;
    int ok = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(hStream, &ok, NULL, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (!is_capturing) {
        int rc = sync_graph_queue_if_dirty();
        if (rc != CUDA_SUCCESS) return rc;
    }
    ze_result_t st = g_ze.zeCommandListAppendMemoryCopy(
        cmd, (void *)(uintptr_t)dstDevice, (const void *)(uintptr_t)srcDevice, ByteCount, NULL, 0, NULL);
    if (st == ZE_RESULT_SUCCESS && is_capturing) post_append_capture_step(cap_cl);
    return map_ze_result(st);
}

EXPORT cuMemcpyDtoD_v2(uint64_t dstDevice, uint64_t srcDevice, size_t ByteCount) {
    int rc = cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, NULL);
    if (rc != CUDA_SUCCESS) return rc;
    return cuCtxSynchronize();
}

EXPORT cuMemsetD8Async(uint64_t dstDevice, unsigned char uc, size_t N, void *hStream) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!N || find_dev_range(dstDevice, N) < 0) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(hStream, &ok, NULL, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (!is_capturing) {
        int rc = sync_graph_queue_if_dirty();
        if (rc != CUDA_SUCCESS) return rc;
    }
    ze_result_t st = g_ze.zeCommandListAppendMemoryFill(
        cmd, (void *)(uintptr_t)dstDevice, &uc, 1, N, NULL, 0, NULL);
    if (st == ZE_RESULT_SUCCESS && is_capturing) post_append_capture_step(cap_cl);
    return map_ze_result(st);
}

EXPORT cuMemsetD8_v2(uint64_t dstDevice, unsigned char uc, size_t N) {
    int rc = cuMemsetD8Async(dstDevice, uc, N, NULL);
    if (rc != CUDA_SUCCESS) return rc;
    return cuCtxSynchronize();
}

EXPORT cuMemsetD32_v2(uint64_t dstDevice, unsigned int ui, size_t N) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!N || N > (SIZE_MAX / sizeof(uint32_t))) return CUDA_ERROR_INVALID_VALUE;
    size_t bytes = N * sizeof(uint32_t);
    if (find_dev_range(dstDevice, bytes) < 0) return CUDA_ERROR_INVALID_VALUE;
    int ok = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(NULL, &ok, NULL, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    if (is_capturing) return CUDA_ERROR_NOT_SUPPORTED;
    int rc = sync_graph_queue_if_dirty();
    if (rc != CUDA_SUCCESS) return rc;
    ze_result_t st = g_ze.zeCommandListAppendMemoryFill(
        cmd, (void *)(uintptr_t)dstDevice, &ui, sizeof(uint32_t), bytes, NULL, 0, NULL);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    return cuCtxSynchronize();
}

EXPORT cuPointerIsDevice(int *is_dev, uint64_t addr, size_t size) {
    if (!is_dev) return CUDA_ERROR_INVALID_VALUE;
    *is_dev = (find_dev_range(addr, size ? size : 1) >= 0) ? 1 : 0;
    return CUDA_SUCCESS;
}

EXPORT cuCtxGetCurrent(void **pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = g_context;
    return CUDA_SUCCESS;
}

/* ==================== Modules, Native Cache & Kernels ==================== */

static int load_spirv_module(void **out, const uint8_t *image, size_t size) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!out || !image || size < 20 || (size % 4) != 0) return CUDA_ERROR_INVALID_IMAGE;

    uint32_t magic = 0;
    memcpy(&magic, image, 4);
    if (magic != SPIRV_MAGIC) return CUDA_ERROR_INVALID_IMAGE;

    int mslot = -1;
    for (int i = 0; i < MODULE_LIMIT; ++i) {
        if (!g_modules[i].used) { mslot = i; break; }
    }
    if (mslot < 0) return CUDA_ERROR_OUT_OF_MEMORY;

    uint8_t *spv_copy = (uint8_t *)malloc(size);
    if (!spv_copy) return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(spv_copy, image, size);

    char flags_buf[256];
    const char *build_flags = NULL;
    DWORD flen = GetEnvironmentVariableA("ARC_CUDA_BUILD_FLAGS", flags_buf, sizeof(flags_buf));
    if (flen > 0 && flen < sizeof(flags_buf)) {
        build_flags = flags_buf[0] ? flags_buf : NULL;
    }

    char cache_path[MAX_PATH];
    cache_path[0] = '\0';
    int cache_enabled = 1;
    char nocache[16];
    if (GetEnvironmentVariableA("ARC_CUDA_DISABLE_CACHE", nocache, sizeof(nocache)) > 0 && nocache[0] == '1')
        cache_enabled = 0;
    if (cache_enabled)
        build_cache_path(cache_path, sizeof(cache_path), image, size, build_flags);

    ze_module_handle_t mod = NULL;
    if (cache_enabled && cache_path[0]) {
        size_t native_sz = 0;
        uint8_t *native_buf = read_whole_file(cache_path, &native_sz);
        if (native_buf && native_sz > 0) {
            ze_module_desc_t ndesc = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .pNext = NULL,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = native_sz,
                .pInputModule = native_buf,
                .pBuildFlags = NULL,
                .pConstants = NULL
            };
            if (g_ze.zeModuleCreate(g_context, g_device, &ndesc, &mod, NULL) != ZE_RESULT_SUCCESS) {
                mod = NULL;
            }
        }
        free(native_buf);
    }

    if (!mod) {
        ze_module_desc_t sdesc = {
            .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
            .pNext = NULL,
            .format = ZE_MODULE_FORMAT_IL_SPIRV,
            .inputSize = size,
            .pInputModule = image,
            .pBuildFlags = build_flags,
            .pConstants = NULL
        };
        ze_module_build_log_handle_t log = NULL;
        ze_result_t st = g_ze.zeModuleCreate(g_context, g_device, &sdesc, &mod, &log);
        if (st != ZE_RESULT_SUCCESS && build_flags != NULL) {
            if (log) { g_ze.zeModuleBuildLogDestroy(log); log = NULL; }
            build_flags = NULL;
            sdesc.pBuildFlags = NULL;
            if (cache_enabled)
                build_cache_path(cache_path, sizeof(cache_path), image, size, NULL);
            st = g_ze.zeModuleCreate(g_context, g_device, &sdesc, &mod, &log);
        }
        log_module_build_log(log);
        if (st != ZE_RESULT_SUCCESS) {
            free(spv_copy);
            return CUDA_ERROR_INVALID_IMAGE;
        }
        if (cache_enabled && cache_path[0]) {
            size_t nsz = 0;
            if (g_ze.zeModuleGetNativeBinary(mod, &nsz, NULL) == ZE_RESULT_SUCCESS && nsz > 0) {
                uint8_t *nbuf = (uint8_t *)malloc(nsz);
                if (nbuf) {
                    if (g_ze.zeModuleGetNativeBinary(mod, &nsz, nbuf) == ZE_RESULT_SUCCESS) {
                        write_whole_file(cache_path, nbuf, nsz);
                    }
                    free(nbuf);
                }
            }
        }
    }

    g_modules[mslot].entry[0]=0;
    g_modules[mslot].used = 1;
    g_modules[mslot].handle = mod;
    g_modules[mslot].spirv_copy = spv_copy;
    g_modules[mslot].spirv_size = size;
    *out = &g_modules[mslot];
    return CUDA_SUCCESS;
}

#include "ptx_v7.h"
#include "gr_native.h"
EXPORT cuModuleLoad(void **out, const char *name) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!out || !name) return CUDA_ERROR_INVALID_VALUE;
    size_t sz = 0;
    uint8_t *buf = read_whole_file(name, &sz);
    if (!buf) return CUDA_ERROR_NOT_FOUND;
    int rc = load_spirv_module(out, buf, sz);
    free(buf);
    return rc;
}

EXPORT cuModuleLoadDataSized(void **out, const void *image, size_t size) {
    return load_spirv_module(out, (const uint8_t *)image, size);
}

EXPORT cuModuleLoadData(void **out, const void *image) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    if (!out || !image) return CUDA_ERROR_INVALID_VALUE;
    *out=NULL;
    const char *s=image;
    if(*s!='.' && *s!='/' && !isspace((unsigned char)*s))return CUDA_ERROR_NOT_SUPPORTED;
    return load_ptx7(out,s);
}

EXPORT cuModuleLoadDataEx(void **out, const void *image, unsigned int numOptions, void *options, void **optionValues) {
    if(numOptions)return CUDA_ERROR_NOT_SUPPORTED;
    (void)options; (void)optionValues;
    return cuModuleLoadData(out, image);
}

EXPORT cuModuleGetFunction(void **out, void *handle, const char *name) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    ModuleSlot *ms = (ModuleSlot *)handle;
    if (!out || !name || !ms || ms < g_modules || ms >= g_modules + MODULE_LIMIT || !ms->used)
        return CUDA_ERROR_INVALID_VALUE;

    int kslot = -1;
    for (int i = 0; i < KERNEL_LIMIT; ++i) {
        if (!g_kernels[i].used) { kslot = i; break; }
    }
    if (kslot < 0) return CUDA_ERROR_OUT_OF_MEMORY;

    if(ms->entry[0] && strcmp(ms->entry,name)) return CUDA_ERROR_NOT_FOUND;
    ze_kernel_desc_t kdesc = {
        .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC,
        .pNext = NULL,
        .flags = 0,
        .pKernelName = ms->entry[0]?"arc_ptx":name
    };
    ze_kernel_handle_t kh = NULL;
    ze_result_t st = g_ze.zeKernelCreate(ms->handle, &kdesc, &kh);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
    if(ms->entry[0]){
        st=g_ze.zeKernelSetIndirectAccess(kh,ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE);
        if(st){g_ze.zeKernelDestroy(kh);return map_ze_result(st);}
    }

    g_kernels[kslot].used = 1;
    g_kernels[kslot].handle = kh;
    g_kernels[kslot].owner = ms;
    g_kernels[kslot].num_args = 0;
    g_kernels[kslot].args_parsed = 0;

    infer_spirv_kernel_args(&g_kernels[kslot], name);
    if(ms->entry[0]){
        g_kernels[kslot].args_parsed=1;
        g_kernels[kslot].num_args=ms->argc;
        memcpy(g_kernels[kslot].arg_sizes,ms->sizes,sizeof(ms->sizes));
    }
    if (!g_kernels[kslot].args_parsed) {
        ze_kernel_properties_t kprops = { .stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES };
        if (g_ze.zeKernelGetProperties(kh, &kprops) == ZE_RESULT_SUCCESS &&
            kprops.numKernelArgs > 0 && kprops.numKernelArgs <= MAX_KERNEL_ARGS) {
            g_kernels[kslot].num_args = kprops.numKernelArgs;
        }
    }

    *out = &g_kernels[kslot];
    return CUDA_SUCCESS;
}

EXPORT cuLaunchKernel(void *function, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned shared,
                      void *stream, void **arguments, void **extra) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    KernelSlot *ks = (KernelSlot *)function;
    if (!ks || ks < g_kernels || ks >= g_kernels + KERNEL_LIMIT || !ks->used)
        return CUDA_ERROR_INVALID_VALUE;
    if (!gx || !gy || !gz || !bx || !by || !bz || extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (shared) return CUDA_ERROR_NOT_SUPPORTED;
    if ((uint64_t)gx * bx > UINT32_MAX || (uint64_t)gy * by > UINT32_MAX || (uint64_t)gz * bz > UINT32_MAX)
        return CUDA_ERROR_INVALID_VALUE;

    int ok = 0, is_capturing = 0;
    GraphCmdList *cap_cl = NULL;
    ze_command_list_handle_t cmd = resolve_stream_ex(stream, &ok, NULL, &is_capturing, &cap_cl);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;

    if (!is_capturing) {
        int rc = sync_graph_queue_if_dirty();
        if (rc != CUDA_SUCCESS) return rc;
    }

    ze_result_t st = g_ze.zeKernelSetGroupSize(ks->handle, bx, by, bz);
    if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);

    uint32_t nargs = ks->num_args;
    if (nargs > 0) {
        if (!arguments) return CUDA_ERROR_INVALID_VALUE;
        for (uint32_t i = 0; i < nargs; ++i) {
            if (!arguments[i]) return CUDA_ERROR_INVALID_VALUE;
            size_t asz = ks->args_parsed ? ks->arg_sizes[i] : sizeof(uint64_t);
            st = g_ze.zeKernelSetArgumentValue(ks->handle, i, asz, arguments[i]);
            if (st != ZE_RESULT_SUCCESS) return map_ze_result(st);
        }
    }

    ze_group_count_t groups = { gx, gy, gz };
    st = g_ze.zeCommandListAppendLaunchKernel(cmd, ks->handle, &groups, NULL, 0, NULL);
    if (st == ZE_RESULT_SUCCESS && is_capturing) post_append_capture_step(cap_cl);
    return map_ze_result(st);
}

EXPORT arcKernelInfo(void *function,size_t *local,size_t *private_bytes,unsigned *threads){
    KernelSlot *ks=function;
    if(!ks||ks<g_kernels||ks>=g_kernels+KERNEL_LIMIT||!ks->used)return CUDA_ERROR_INVALID_VALUE;
    ze_kernel_properties_t props={.stype=ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    ze_result_t rc=g_ze.zeKernelGetProperties(ks->handle,&props);
    if(rc)return map_ze_result(rc);
    *local=props.localMemSize;*private_bytes=props.privateMemSize;
    *threads=props.maxNumSubgroups*props.maxSubgroupSize;
    if(*threads>1024)*threads=1024;
    return CUDA_SUCCESS;
}
EXPORT cuModuleUnload(void *handle) {
    if (!g_context) return CUDA_ERROR_INVALID_CONTEXT;
    ModuleSlot *ms = (ModuleSlot *)handle;
    if (!ms || ms < g_modules || ms >= g_modules + MODULE_LIMIT || !ms->used)
        return CUDA_ERROR_INVALID_VALUE;

    (void)sync_graph_queue_if_dirty();
    g_ze.zeCommandListHostSynchronize(g_default_cmd, UINT64_MAX);
    for (int i = 0; i < KERNEL_LIMIT; ++i) {
        if (g_kernels[i].used && g_kernels[i].owner == ms) {
            g_ze.zeKernelDestroy(g_kernels[i].handle);
            g_kernels[i].used = 0;
            g_kernels[i].handle = NULL;
            g_kernels[i].owner = NULL;
        }
    }
    ze_result_t st = g_ze.zeModuleDestroy(ms->handle);
    free(ms->spirv_copy);
    ms->used = 0;
    ms->handle = NULL;
    ms->spirv_copy = NULL;
    ms->spirv_size = 0;
    return map_ze_result(st);
}
