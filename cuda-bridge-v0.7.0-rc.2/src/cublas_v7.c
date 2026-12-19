/*
 * Arc-B580-CUDA-Bridge v0.7 - Standard cuBLAS C ABI Shim (cublas64_12.dll)
 * Supports FP32, FP16 (CUDA_R_16F), and BF16 (CUDA_R_16BF) GEMM & 3D Batched GEMM
 * via unified Zig SPIR-V compute kernels, plus cublasSgemv_v2 / cublasHgemm / cublasGemmEx.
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
    CUDA_R_16F = 2,
    CUDA_R_16BF = 14,
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_16F_PEDANTIC = 65,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_32F_FAST_16F = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77
};

enum {
    KIND_F32 = 0,
    KIND_F16 = 1,
    KIND_BF16 = 2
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
    void *workspace;
    size_t workspace_bytes;
} CublasCtx;

CUBLAS_EXPORT int cublasSetMathMode(void *handle,int mode){
    CublasCtx *c=handle;
    if(!c||!c->valid)return CUBLAS_STATUS_NOT_INITIALIZED;
    return mode==0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}
CUBLAS_EXPORT int cublasSetWorkspace_v2(void *handle,void *workspace,size_t length){
    CublasCtx *c=handle;
    if(!c||!c->valid)return CUBLAS_STATUS_NOT_INITIALIZED;
    if(length && (!workspace || ((uintptr_t)workspace & 255)))return CUBLAS_STATUS_INVALID_VALUE;
    c->workspace=workspace;c->workspace_bytes=length;
    return CUBLAS_STATUS_SUCCESS;
}

static struct {
    HMODULE drv;
    void *spv_mod;
    void *gemm[5][4];         /* f32/f16/bf16/f16-to-f32/bf16-to-f32 */
    void *gemm_batched[3][4]; /* [kind: f32/f16/bf16][layout: nn/nt/tn/tt] */
    void *fn_gemv_f32;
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

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t e = 113u;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; e -= 1; }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res;
    memcpy(&res, &out, sizeof(res));
    return res;
}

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
    g_bl.drv = NULL;
    if (!g_bl.drv) {
        build_sibling_path(dll_path, sizeof(dll_path), "nvcuda.dll");
        g_bl.drv = LoadLibraryA(dll_path);
    }
    if (!g_bl.drv || !GetProcAddress(g_bl.drv,"arcKernelInfo")) return CUBLAS_STATUS_NOT_INITIALIZED;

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
    build_sibling_path(spv_path, sizeof(spv_path), "kernels_v7.spv");
    if (g_bl.cuModuleLoad(&g_bl.spv_mod, spv_path) != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;

    static const char *k_gemm_names[3][4] = {
        { "sgemm_nn_f32", "sgemm_nt_f32", "sgemm_tn_f32", "sgemm_tt_f32" },
        { "hgemm_nn_f16", "hgemm_nt_f16", "hgemm_tn_f16", "hgemm_tt_f16" },
        { "bgemm_nn_bf16", "bgemm_nt_bf16", "bgemm_tn_bf16", "bgemm_tt_bf16" }
    };
    static const char *k_batched_names[3][4] = {
        { "sgemm_batched_nn_f32", "sgemm_batched_nt_f32", "sgemm_batched_tn_f32", "sgemm_batched_tt_f32" },
        { "hgemm_batched_nn_f16", "hgemm_batched_nt_f16", "hgemm_batched_tn_f16", "hgemm_batched_tt_f16" },
        { "bgemm_batched_nn_bf16", "bgemm_batched_nt_bf16", "bgemm_batched_tn_bf16", "bgemm_batched_tt_bf16" }
    };
    for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 4; ++l) {
            if (g_bl.cuModuleGetFunction(&g_bl.gemm[k][l], g_bl.spv_mod, k_gemm_names[k][l]) != 0 ||
                g_bl.cuModuleGetFunction(&g_bl.gemm_batched[k][l], g_bl.spv_mod, k_batched_names[k][l]) != 0) {
                return CUBLAS_STATUS_INTERNAL_ERROR;
            }
        }
    }
    for(int k=1;k<=2;k++)for(int j=0;j<4;j++){
        char name[64];
        snprintf(name,sizeof(name),"mixed_%s",k_gemm_names[k][j]);
        if(g_bl.cuModuleGetFunction(&g_bl.gemm[k+2][j],g_bl.spv_mod,name))return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    if (g_bl.cuModuleGetFunction(&g_bl.fn_gemv_f32, g_bl.spv_mod, "gemv_f32") != 0 ||
        g_bl.cuModuleGetFunction(&g_bl.fn_saxpy, g_bl.spv_mod, "saxpy_f32") != 0) {
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }

    g_bl.ready = 1;
    return CUBLAS_STATUS_SUCCESS;
}

static int cuda_dtype_to_kind(int dt) {
    if (dt == CUDA_R_32F) return KIND_F32;
    if (dt == CUDA_R_16F) return KIND_F16;
    if (dt == CUDA_R_16BF) return KIND_BF16;
    return -1;
}

static size_t kind_elem_bytes(int kind) {
    return (kind == KIND_F32) ? 4u : 2u;
}

static int resolve_scalars(int compute_or_dtype, const void *alpha, const void *beta, float *a_out, float *b_out) {
    if (!alpha || !beta) return 0;
    if (compute_or_dtype == CUDA_R_16F || compute_or_dtype == CUBLAS_COMPUTE_16F || compute_or_dtype == CUBLAS_COMPUTE_16F_PEDANTIC) {
        uint16_t ha = 0, hb = 0;
        memcpy(&ha, alpha, sizeof(ha));
        memcpy(&hb, beta, sizeof(hb));
        *a_out = fp16_to_f32(ha);
        *b_out = fp16_to_f32(hb);
        return 1;
    }
    memcpy(a_out, alpha, sizeof(float));
    memcpy(b_out, beta, sizeof(float));
    return 1;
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

static int dispatch_gemm_typed(
    CublasCtx *ctx, int kind,
    int transa, int transb,
    int m, int n, int k,
    float alpha,
    const void *A, int lda,
    const void *B, int ldb,
    float beta,
    void *C, int ldc
) {
    if (kind < 0 || kind > 4) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m <= 0 || n <= 0 || k <= 0 || !A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    int aT = (transa != CUBLAS_OP_N);
    int bT = (transb != CUBLAS_OP_N);
    if (lda < (aT ? k : m) || ldb < (bT ? n : k) || ldc < m)
        return CUBLAS_STATUS_INVALID_VALUE;

    int layout = (bT ? 2 : 0) | (aT ? 1 : 0);
    if(layout==1&&(kind==3||kind==4)&&!(m%16)&&!(k%16)&&n>=8&&!getenv("ARC07_NO_XMX")){
        typedef int (WINAPI *XeFn)(const void*,const void*,void*,int,int,int,int,int,int,int,float,float,void*);
        XeFn xe=(XeFn)(uintptr_t)GetProcAddress(g_bl.drv,"arcXeGemm");
        if(xe){
            int rc=xe(A,B,C,m,n,k,lda,ldb,ldc,kind==4,alpha,beta,ctx->stream);
            static unsigned logged=0;
            if(getenv("ARC07_PF_TRACE")&&logged++<8)fprintf(stderr,"[arc07] XMX kind=%d m=%d n=%d k=%d status=%d\n",kind,m,n,k,rc);
            return rc?CUBLAS_STATUS_EXECUTION_FAILED:CUBLAS_STATUS_SUCCESS;
        }
    }
    void *fn = g_bl.gemm[kind][layout];

    uint64_t left_ptr = (uint64_t)(uintptr_t)B;
    uint64_t right_ptr = (uint64_t)(uintptr_t)A;
    uint64_t c_ptr = (uint64_t)(uintptr_t)C;
    uint32_t rowM = (uint32_t)n;
    uint32_t rowN = (uint32_t)m;
    uint32_t rowK = (uint32_t)k;
    uint32_t left_ld = (uint32_t)ldb;
    uint32_t right_ld = (uint32_t)lda;
    uint32_t c_ld = (uint32_t)ldc;

    void *params[11] = {
        &left_ptr, &right_ptr, &c_ptr,
        &rowM, &rowN, &rowK,
        &left_ld, &right_ld, &c_ld,
        &alpha, &beta
    };
    unsigned tx = 16, ty = 16;
    unsigned cols_w = (rowN + 3u) / 4u;
    unsigned rows_w = (rowM + 3u) / 4u;
    unsigned gx = (cols_w + tx - 1u) / tx;
    unsigned gy = (rows_w + ty - 1u) / ty;

    int rc = g_bl.cuLaunchKernel(fn, gx, gy, 1, tx, ty, 1, 0, ctx->stream, params, NULL);
    return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

static int dispatch_gemm_batched_typed(
    CublasCtx *ctx, int kind,
    int transa, int transb,
    int m, int n, int k,
    float alpha,
    const void *A, int lda, long long strideA,
    const void *B, int ldb, long long strideB,
    float beta,
    void *C, int ldc, long long strideC,
    int batchCount
) {
    if (kind < 0 || kind > 2) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchCount == 0) return CUBLAS_STATUS_SUCCESS;

    if (batchCount == 1 || strideA < 0 || strideB < 0 || strideC < 0) {
        size_t eb = kind_elem_bytes(kind);
        for (int i = 0; i < batchCount; ++i) {
            int st = dispatch_gemm_typed(
                ctx, kind, transa, transb, m, n, k, alpha,
                (const uint8_t *)A + (ptrdiff_t)i * strideA * (ptrdiff_t)eb, lda,
                (const uint8_t *)B + (ptrdiff_t)i * strideB * (ptrdiff_t)eb, ldb,
                beta,
                (uint8_t *)C + (ptrdiff_t)i * strideC * (ptrdiff_t)eb, ldc);
            if (st != CUBLAS_STATUS_SUCCESS) return st;
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    if (m <= 0 || n <= 0 || k <= 0 || !A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    int aT = (transa != CUBLAS_OP_N);
    int bT = (transb != CUBLAS_OP_N);
    if (lda < (aT ? k : m) || ldb < (bT ? n : k) || ldc < m)
        return CUBLAS_STATUS_INVALID_VALUE;

    int layout = (bT ? 2 : 0) | (aT ? 1 : 0);
    void *fn = g_bl.gemm_batched[kind][layout];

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

    void *params[14] = {
        &left_ptr, &right_ptr, &c_ptr,
        &rowM, &rowN, &rowK,
        &left_ld, &right_ld, &c_ld,
        &left_stride, &right_stride, &c_stride,
        &alpha, &beta
    };
    unsigned tx = 16, ty = 16;
    unsigned cols_w = (rowN + 3u) / 4u;
    unsigned rows_w = (rowM + 3u) / 4u;
    unsigned gx = (cols_w + tx - 1u) / tx;
    unsigned gy = (rows_w + ty - 1u) / ty;

    int rc = g_bl.cuLaunchKernel(fn, gx, gy, (unsigned)batchCount, tx, ty, 1, 0, ctx->stream, params, NULL);
    return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

CUBLAS_EXPORT int cublasSgemm_v2(
    void *handle, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int lda, const float *B, int ldb,
    const float *beta, float *C, int ldc
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_typed(ctx, KIND_F32, transa, transb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
}

CUBLAS_EXPORT int cublasHgemm(
    void *handle, int transa, int transb, int m, int n, int k,
    const uint16_t *alpha, const uint16_t *A, int lda, const uint16_t *B, int ldb,
    const uint16_t *beta, uint16_t *C, int ldc
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_typed(
        ctx, KIND_F16, transa, transb, m, n, k,
        fp16_to_f32(*alpha), A, lda, B, ldb, fp16_to_f32(*beta), C, ldc);
}

CUBLAS_EXPORT int cublasSgemmEx(
    void *handle, int transa, int transb, int m, int n, int k,
    const void *alpha, const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb,
    const void *beta, void *C, int Ctype, int ldc
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (Atype != Btype || Atype != Ctype) return CUBLAS_STATUS_NOT_SUPPORTED;
    int kind = cuda_dtype_to_kind(Atype);
    if (kind < 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    float a = 0.0f, b = 0.0f;
    if (!resolve_scalars(CUDA_R_32F, alpha, beta, &a, &b)) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_typed(ctx, kind, transa, transb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
}

CUBLAS_EXPORT int cublasGemmEx(
    void *handle, int transa, int transb, int m, int n, int k,
    const void *alpha, const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb,
    const void *beta, void *C, int Ctype, int ldc,
    int computeType, int algo
) {
    (void)algo;
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    int kind = cuda_dtype_to_kind(Atype);
    if(Atype==Btype && Ctype==CUDA_R_32F && (kind==1||kind==2) &&
       (computeType==CUBLAS_COMPUTE_32F||computeType==CUDA_R_32F))kind+=2;
    else if(kind<0||Atype!=Btype||Atype!=Ctype){
        fprintf(stderr,"[arc07] unsupported GEMM types %d %d %d compute %d\n",Atype,Btype,Ctype,computeType);
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    float a = 0.0f, b = 0.0f;
    if (!resolve_scalars(computeType, alpha, beta, &a, &b)) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_typed(ctx, kind, transa, transb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
}

CUBLAS_EXPORT int cublasSgemmStridedBatched(
    void *handle, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int lda, long long strideA,
    const float *B, int ldb, long long strideB,
    const float *beta, float *C, int ldc, long long strideC,
    int batchCount
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_batched_typed(
        ctx, KIND_F32, transa, transb, m, n, k,
        *alpha, A, lda, strideA, B, ldb, strideB, *beta, C, ldc, strideC, batchCount);
}

CUBLAS_EXPORT int cublasGemmStridedBatchedEx(
    void *handle, int transa, int transb, int m, int n, int k,
    const void *alpha, const void *A, int Atype, int lda, long long strideA,
    const void *B, int Btype, int ldb, long long strideB,
    const void *beta, void *C, int Ctype, int ldc, long long strideC,
    int batchCount, int computeType, int algo
) {
    (void)algo;
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (Atype != Btype || Atype != Ctype) return CUBLAS_STATUS_NOT_SUPPORTED;
    int kind = cuda_dtype_to_kind(Atype);
    if (kind < 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    float a = 0.0f, b = 0.0f;
    if (!resolve_scalars(computeType, alpha, beta, &a, &b)) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch_gemm_batched_typed(
        ctx, kind, transa, transb, m, n, k,
        a, A, lda, strideA, B, ldb, strideB, b, C, ldc, strideC, batchCount);
}

CUBLAS_EXPORT int cublasSgemv_v2(
    void *handle, int trans, int m, int n,
    const float *alpha, const float *A, int lda,
    const float *x, int incx,
    const float *beta, float *y, int incy
) {
    CublasCtx *ctx = (CublasCtx *)handle;
    if (!ctx || !ctx->valid || !g_bl.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m <= 0 || n <= 0 || !alpha || !beta || !A || !x || !y || lda < m || incx != 1 || incy != 1)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (trans != CUBLAS_OP_N) {
        /* y(n) = alpha * A^T(n, m) * x(m) + beta * y(n): rows are contiguous columns of A. */
        uint64_t w_ptr = (uint64_t)(uintptr_t)A;
        uint64_t x_ptr = (uint64_t)(uintptr_t)x;
        uint64_t y_ptr = (uint64_t)(uintptr_t)y;
        uint32_t out_rows = (uint32_t)n;
        uint32_t in_k = (uint32_t)m;
        uint32_t ldw = (uint32_t)lda;
        float a_val = *alpha, b_val = *beta;
        void *params[8] = { &w_ptr, &x_ptr, &y_ptr, &out_rows, &in_k, &ldw, &a_val, &b_val };
        unsigned bx = 128;
        unsigned gx = (out_rows + bx - 1u) / bx;
        int rc = g_bl.cuLaunchKernel(g_bl.fn_gemv_f32, gx, 1, 1, bx, 1, 1, 0, ctx->stream, params, NULL);
        return (rc == 0) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
    }

    return dispatch_gemm_typed(ctx, KIND_F32, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, n, *alpha, A, lda, x, n, *beta, y, m);
}

CUBLAS_EXPORT int cublasSaxpy_v2(
    void *handle, int n, const float *alpha,
    const float *x, int incx, float *y, int incy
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
