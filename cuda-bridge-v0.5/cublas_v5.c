/*
 * Arc-B580-CUDA-Bridge v0.5 - Standard cuBLAS C ABI Shim (arc_cublas_v5.dll)
 * Routes cublasSgemm_v2, cublasSgemmEx (FP32), single-launch 3D
 * cublasSgemmStridedBatched, and cublasSaxpy_v2 to Zig-compiled SPIR-V kernels on Arc B580.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUBLAS_EXPORT __declspec(dllexport)

enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15
};

enum {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
};

enum {
    CUDA_R_32F = 0,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 74
};

typedef int (WINAPI *pfn_cuInit)(unsigned);
typedef int (WINAPI *pfn_cuDeviceGet)(int *, int);
typedef int (WINAPI *pfn_cuCtxCreate_v2)(void **, unsigned, int);
typedef int (WINAPI *pfn_cuCtxGetCurrent)(void **);
typedef int (WINAPI *pfn_cuModuleLoad)(void **, const char *);
typedef int (WINAPI *pfn_cuModuleUnload)(void *);
typedef int (WINAPI *pfn_cuModuleGetFunction)(void **, void *, const char *);
typedef int (WINAPI *pfn_cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);

typedef struct {
    void *stream;
    int valid;
} CublasCtx;

static struct {
    HMODULE drv;
    void *spv_mod;
    void *fn_nn;
    void *fn_nt;
    void *fn_tn;
    void *fn_tt;
    void *fn_batched_nn;
    void *fn_batched_nt;
    void *fn_batched_tn;
    void *fn_batched_tt;
    void *fn_saxpy;
    int ready;
    pfn_cuInit cuInit;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuCtxCreate_v2 cuCtxCreate_v2;
    pfn_cuCtxGetCurrent cuCtxGetCurrent;
    pfn_cuModuleLoad cuModuleLoad;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuLaunchKernel cuLaunchKernel;
} g_bl = {0};

static void build_sibling_path(char *out, size_t cap, const char *filename) {
    HMODULE self = NULL;
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCSTR)(uintptr_t)&build_sibling_path, &self)) {
        DWORD n = GetModuleFileNameA(self, out, (DWORD)cap);
        if (n > 0 && n < cap) {
            char *slash = strrchr(out, '\\');
            if (slash) {
                snprintf(slash + 1, cap - (size_t)(slash + 1 - out), "%s", filename);
                return;
            }
        }
    }
    snprintf(out, cap, "%s", filename);
}

static int ensure_cublas_init(void) {
    if (g_bl.ready) return CUBLAS_STATUS_SUCCESS;

    char dll_path[MAX_PATH];
    g_bl.drv = GetModuleHandleA("arc_cuda_v5.dll");
    if (!g_bl.drv) {
        build_sibling_path(dll_path, sizeof(dll_path), "arc_cuda_v5.dll");
        g_bl.drv = LoadLibraryA(dll_path);
        if (!g_bl.drv) g_bl.drv = LoadLibraryA("arc_cuda_v5.dll");
    }
    if (!g_bl.drv) return CUBLAS_STATUS_NOT_INITIALIZED;

#define LOAD(fn) do { g_bl.fn = (pfn_##fn)(uintptr_t)GetProcAddress(g_bl.drv, #fn); if (!g_bl.fn) return CUBLAS_STATUS_INTERNAL_ERROR; } while (0)
    LOAD(cuInit);
    LOAD(cuDeviceGet);
    LOAD(cuCtxCreate_v2);
    LOAD(cuCtxGetCurrent);
    LOAD(cuModuleLoad);
    LOAD(cuModuleUnload);
    LOAD(cuModuleGetFunction);
    LOAD(cuLaunchKernel);
#undef LOAD

    if (g_bl.cuInit(0) != 0) return CUBLAS_STATUS_NOT_INITIALIZED;
    void *ctx = NULL;
    if (g_bl.cuCtxGetCurrent(&ctx) != 0) return CUBLAS_STATUS_INTERNAL_ERROR;
    if (!ctx) {
        int dev = 0;
        if (g_bl.cuDeviceGet(&dev, 0) != 0) return CUBLAS_STATUS_NOT_INITIALIZED;
        if (g_bl.cuCtxCreate_v2(&ctx, 0, dev) != 0) return CUBLAS_STATUS_ALLOC_FAILED;
    }

    char spv_path[MAX_PATH];
    build_sibling_path(spv_path, sizeof(spv_path), "kernels_v5.spv");
    if (g_bl.cuModuleLoad(&g_bl.spv_mod, spv_path) != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;

    if (g_bl.cuModuleGetFunction(&g_bl.fn_nn, g_bl.spv_mod, "sgemm_nn_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_nt, g_bl.spv_mod, "sgemm_nt_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_tn, g_bl.spv_mod, "sgemm_tn_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_tt, g_bl.spv_mod, "sgemm_tt_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_batched_nn, g_bl.spv_mod, "sgemm_batched_nn_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_batched_nt, g_bl.spv_mod, "sgemm_batched_nt_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_batched_tn, g_bl.spv_mod, "sgemm_batched_tn_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_batched_tt, g_bl.spv_mod, "sgemm_batched_tt_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_saxpy, g_bl.spv_mod, "saxpy_f32") != 0) {
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }

    g_bl.ready = 1;
    return CUBLAS_STATUS_SUCCESS;
}

CUBLAS_EXPORT int cublasCreate_v2(void **handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    int rc = ensure_cublas_init();
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    CublasCtx *c = (CublasCtx *)calloc(1, sizeof(CublasCtx));
    if (!c) return CUBLAS_STATUS_ALLOC_FAILED;
    c->valid = 1;
    *handle = c;
    return CUBLAS_STATUS_SUCCESS;
}

CUBLAS_EXPORT int cublasDestroy_v2(void *handle) {
    CublasCtx *c = (CublasCtx *)handle;
    if (!c || !c->valid) return CUBLAS_STATUS_NOT_INITIALIZED;
    c->valid = 0;
    free(c);
    return CUBLAS_STATUS_SUCCESS;
}

CUBLAS_EXPORT int cublasSetStream_v2(void *handle, void *streamId) {
    CublasCtx *c = (CublasCtx *)handle;
    if (!c || !c->valid) return CUBLAS_STATUS_NOT_INITIALIZED;
    c->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

CUBLAS_EXPORT int cublasGetStream_v2(void *handle, void **streamId) {
    CublasCtx *c = (CublasCtx *)handle;
    if (!c || !c->valid) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!streamId) return CUBLAS_STATUS_INVALID_VALUE;
    *streamId = c->stream;
    return CUBLAS_STATUS_SUCCESS;
}

static int dispatch_sgemm(
    CublasCtx *ctx,
    int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc
) {
    if (m <= 0 || n <= 0 || k <= 0 || !alpha || !beta || !A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    int aT = (transa != CUBLAS_OP_N);
    int bT = (transb != CUBLAS_OP_N);
    if (lda < (aT ? k : m) || ldb < (bT ? n : k) || ldc < m)
        return CUBLAS_STATUS_INVALID_VALUE;

    void *fn = NULL;
    if (!bT && !aT) fn = g_bl.fn_nn;
    else if (!bT && aT) fn = g_bl.fn_nt;
    else if (bT && !aT) fn = g_bl.fn_tn;
    else fn = g_bl.fn_tt;

    uint64_t left_ptr = (uint64_t)(uintptr_t)B;
    uint64_t right_ptr = (uint64_t)(uintptr_t)A;
    uint64_t c_ptr = (uint64_t)(uintptr_t)C;
    uint32_t rowM = (uint32_t)n;
    uint32_t rowN = (uint32_t)m;
    uint32_t rowK = (uint32_t)k;
    uint32_t left_ld = (uint32_t)ldb;
    uint32_t right_ld = (uint32_t)lda;
    uint32_t c_ld = (uint32_t)ldc;
    float a_val = *alpha;
    float b_val = *beta;

    void *params[11] = {
        &left_ptr, &right_ptr, &c_ptr,
        &rowM, &rowN, &rowK,
        &left_ld, &right_ld, &c_ld,
        &a_val, &b_val
    };
    unsigned tx = 16, ty = 16;
    unsigned cols_w = (rowN + 3u) / 4u;
    unsigned rows_w = (rowM + 3u) / 4u;
    unsigned gx = (cols_w + tx - 1u) / tx;
    unsigned gy = (rows_w + ty - 1u) / ty;

    int rc = g_bl.cuLaunchKernel(fn, gx, gy, 1, tx, ty, 1, 0, ctx->stream, params, NULL);
    return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

static int dispatch_sgemm_batched_3d(
    CublasCtx *ctx,
    int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda, long long strideA,
    const float *B, int ldb, long long strideB,
    const float *beta,
    float *C, int ldc, long long strideC,
    int batchCount
) {
    if (m <= 0 || n <= 0 || k <= 0 || !alpha || !beta || !A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    int aT = (transa != CUBLAS_OP_N);
    int bT = (transb != CUBLAS_OP_N);
    if (lda < (aT ? k : m) || ldb < (bT ? n : k) || ldc < m)
        return CUBLAS_STATUS_INVALID_VALUE;

    void *fn = NULL;
    if (!bT && !aT) fn = g_bl.fn_batched_nn;
    else if (!bT && aT) fn = g_bl.fn_batched_nt;
    else if (bT && !aT) fn = g_bl.fn_batched_tn;
    else fn = g_bl.fn_batched_tt;

    uint64_t left_ptr = (uint64_t)(uintptr_t)B;
    uint64_t right_ptr = (uint64_t)(uintptr_t)A;
    uint64_t c_ptr = (uint64_t)(uintptr_t)C;
    uint32_t rowM = (uint32_t)n;
    uint32_t rowN = (uint32_t)m;
    uint32_t rowK = (uint32_t)k;
    uint32_t left_ld = (uint32_t)ldb;
    uint32_t right_ld = (uint32_t)lda;
    uint32_t c_ld = (uint32_t)ldc;
    uint64_t left_stride = (uint64_t)strideB;
    uint64_t right_stride = (uint64_t)strideA;
    uint64_t c_stride = (uint64_t)strideC;
    float a_val = *alpha;
    float b_val = *beta;

    void *params[14] = {
        &left_ptr, &right_ptr, &c_ptr,
        &rowM, &rowN, &rowK,
        &left_ld, &right_ld, &c_ld,
        &left_stride, &right_stride, &c_stride,
        &a_val, &b_val
    };
    unsigned tx = 16, ty = 16;
    unsigned cols_w = (rowN + 3u) / 4u;
    unsigned rows_w = (rowM + 3u) / 4u;
    unsigned gx = (cols_w + tx - 1u) / tx;
    unsigned gy = (rows_w + ty - 1u) / ty;

    int rc = g_bl.cuLaunchKernel(fn, gx, gy, (unsigned)batchCount, tx, ty, 1, 0, ctx->stream, params, NULL);
    return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

/*
 * Standard column-major cuBLAS SGEMM:
 *   C(m, n) = alpha * op(A)(m, k) * op(B)(k, n) + beta * C(m, n)
 */
CUBLAS_EXPORT int cublasSgemm_v2(
    void *handle,
    int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    return dispatch_sgemm(ctx, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

CUBLAS_EXPORT int cublasSgemmEx(
    void *handle,
    int transa, int transb,
    int m, int n, int k,
    const void *alpha,
    const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb,
    const void *beta,
    void *C, int Ctype, int ldc
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (Atype != CUDA_R_32F || Btype != CUDA_R_32F || Ctype != CUDA_R_32F)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return dispatch_sgemm(
        ctx, transa, transb, m, n, k,
        (const float *)alpha,
        (const float *)A, lda,
        (const float *)B, ldb,
        (const float *)beta,
        (float *)C, ldc);
}

CUBLAS_EXPORT int cublasGemmEx(
    void *handle,
    int transa, int transb,
    int m, int n, int k,
    const void *alpha,
    const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb,
    const void *beta,
    void *C, int Ctype, int ldc,
    int computeType, int algo
) {
    (void)algo;
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (Atype != CUDA_R_32F || Btype != CUDA_R_32F || Ctype != CUDA_R_32F)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (computeType != CUDA_R_32F && computeType != CUBLAS_COMPUTE_32F &&
        computeType != CUBLAS_COMPUTE_32F_PEDANTIC && computeType != CUBLAS_COMPUTE_32F_FAST_TF32)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return dispatch_sgemm(
        ctx, transa, transb, m, n, k,
        (const float *)alpha,
        (const float *)A, lda,
        (const float *)B, ldb,
        (const float *)beta,
        (float *)C, ldc);
}

CUBLAS_EXPORT int cublasSgemmStridedBatched(
    void *handle,
    int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda, long long strideA,
    const float *B, int ldb, long long strideB,
    const float *beta,
    float *C, int ldc, long long strideC,
    int batchCount
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchCount == 0) return CUBLAS_STATUS_SUCCESS;

    if (batchCount > 1 && strideA >= 0 && strideB >= 0 && strideC >= 0) {
        return dispatch_sgemm_batched_3d(
            ctx, transa, transb, m, n, k, alpha,
            A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
    }

    for (int i = 0; i < batchCount; ++i) {
        int st = dispatch_sgemm(
            ctx, transa, transb, m, n, k, alpha,
            A + (ptrdiff_t)i * strideA, lda,
            B + (ptrdiff_t)i * strideB, ldb,
            beta,
            C + (ptrdiff_t)i * strideC, ldc);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLAS_EXPORT int cublasSaxpy_v2(
    void *handle,
    int n,
    const float *alpha,
    const float *x, int incx,
    float *y, int incy
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || !alpha || !x || !y || incx != 1 || incy != 1)
        return CUBLAS_STATUS_INVALID_VALUE;

    uint64_t x_ptr = (uint64_t)(uintptr_t)x;
    uint64_t y_ptr = (uint64_t)(uintptr_t)y;
    uint64_t out_ptr = (uint64_t)(uintptr_t)y;
    float a_val = *alpha;
    uint32_t n_val = (uint32_t)n;

    void *params[5] = { &x_ptr, &y_ptr, &out_ptr, &a_val, &n_val };
    unsigned bx = 256;
    unsigned gx = (n_val + bx - 1u) / bx;
    int rc = g_bl.cuLaunchKernel(g_bl.fn_saxpy, gx, 1, 1, bx, 1, 1, 0, ctx->stream, params, NULL);
    return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
