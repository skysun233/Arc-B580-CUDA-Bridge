/*
 * Arc-B580-CUDA-Bridge v0.6 - Standard cuBLASLt C ABI Shim (arc_cublaslt_v6.dll)
 * Implements descriptor-based cublasLtMatmul supporting FP32 / FP16 / BF16 and
 * strided batch counts, routing execution through sibling arc_cublas_v6.dll.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LT_EXPORT __declspec(dllexport)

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
    CUBLASLT_MATRIX_LAYOUT_TYPE = 0,
    CUBLASLT_MATRIX_LAYOUT_ORDER = 1,
    CUBLASLT_MATRIX_LAYOUT_ROWS = 2,
    CUBLASLT_MATRIX_LAYOUT_COLS = 3,
    CUBLASLT_MATRIX_LAYOUT_LD = 4,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6
};

enum {
    CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0,
    CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4
};

typedef int (*pfn_cublasCreate_v2)(void **);
typedef int (*pfn_cublasDestroy_v2)(void *);
typedef int (*pfn_cublasSetStream_v2)(void *, void *);
typedef int (*pfn_cublasGemmEx)(void *, int, int, int, int, int, const void *, const void *, int, int, const void *, int, int, const void *, void *, int, int, int, int);
typedef int (*pfn_cublasGemmStridedBatchedEx)(void *, int, int, int, int, int, const void *, const void *, int, int, long long, const void *, int, int, long long, const void *, void *, int, int, long long, int, int, int);

typedef struct {
    void *cublas;
    int valid;
} LtHandle;

typedef struct {
    int computeType;
    int scaleType;
    int transa;
    int transb;
} LtMatmulDesc;

typedef struct {
    int dtype;
    int order;
    uint64_t rows;
    uint64_t cols;
    int64_t ld;
    int32_t batchCount;
    int64_t stridedBatchOffset;
} LtMatrixLayout;

typedef struct {
    uint64_t maxWorkspaceBytes;
} LtPref;

typedef struct {
    uint64_t data[8];
} LtHeuristicResult;

static struct {
    HMODULE bl;
    pfn_cublasCreate_v2 cublasCreate_v2;
    pfn_cublasDestroy_v2 cublasDestroy_v2;
    pfn_cublasSetStream_v2 cublasSetStream_v2;
    pfn_cublasGemmEx cublasGemmEx;
    pfn_cublasGemmStridedBatchedEx cublasGemmStridedBatchedEx;
    int ready;
} g_lt = {0};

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

static int ensure_lt_init(void) {
    if (g_lt.ready) return CUBLAS_STATUS_SUCCESS;
    char path[MAX_PATH];
    g_lt.bl = GetModuleHandleA("arc_cublas_v6.dll");
    if (!g_lt.bl) {
        build_sibling_path(path, sizeof(path), "arc_cublas_v6.dll");
        g_lt.bl = LoadLibraryA(path);
        if (!g_lt.bl) g_lt.bl = LoadLibraryA("arc_cublas_v6.dll");
    }
    if (!g_lt.bl) return CUBLAS_STATUS_NOT_INITIALIZED;

#define LOAD(fn) do { g_lt.fn = (pfn_##fn)(uintptr_t)GetProcAddress(g_lt.bl, #fn); if (!g_lt.fn) return CUBLAS_STATUS_INTERNAL_ERROR; } while (0)
    LOAD(cublasCreate_v2);
    LOAD(cublasDestroy_v2);
    LOAD(cublasSetStream_v2);
    LOAD(cublasGemmEx);
    LOAD(cublasGemmStridedBatchedEx);
#undef LOAD

    g_lt.ready = 1;
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtCreate(void **lightHandle) {
    if (!lightHandle) return CUBLAS_STATUS_INVALID_VALUE;
    int rc = ensure_lt_init();
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    LtHandle *h = (LtHandle *)calloc(1, sizeof(LtHandle));
    if (!h) return CUBLAS_STATUS_ALLOC_FAILED;
    rc = g_lt.cublasCreate_v2(&h->cublas);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        free(h);
        return rc;
    }
    h->valid = 1;
    *lightHandle = h;
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtDestroy(void *lightHandle) {
    LtHandle *h = (LtHandle *)lightHandle;
    if (!h || !h->valid) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->valid = 0;
    if (h->cublas) g_lt.cublasDestroy_v2(h->cublas);
    free(h);
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulDescCreate(void **matmulDesc, int computeType, int scaleType) {
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    LtMatmulDesc *d = (LtMatmulDesc *)calloc(1, sizeof(LtMatmulDesc));
    if (!d) return CUBLAS_STATUS_ALLOC_FAILED;
    d->computeType = computeType;
    d->scaleType = scaleType;
    *matmulDesc = d;
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulDescDestroy(void *matmulDesc) {
    free(matmulDesc);
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulDescSetAttribute(void *matmulDesc, int attr, const void *buf, size_t sizeInBytes) {
    LtMatmulDesc *d = (LtMatmulDesc *)matmulDesc;
    if (!d || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    if (sizeInBytes < sizeof(int32_t)) return CUBLAS_STATUS_INVALID_VALUE;
    int32_t v = 0;
    memcpy(&v, buf, sizeof(v));
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: d->computeType = v; return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE:   d->scaleType = v; return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_TRANSA:       d->transa = v; return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_TRANSB:       d->transb = v; return CUBLAS_STATUS_SUCCESS;
    default: return CUBLAS_STATUS_SUCCESS;
    }
}

LT_EXPORT int cublasLtMatrixLayoutCreate(void **matLayout, int type, uint64_t rows, uint64_t cols, int64_t ld) {
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    LtMatrixLayout *l = (LtMatrixLayout *)calloc(1, sizeof(LtMatrixLayout));
    if (!l) return CUBLAS_STATUS_ALLOC_FAILED;
    l->dtype = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->batchCount = 1;
    l->stridedBatchOffset = 0;
    *matLayout = l;
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatrixLayoutDestroy(void *matLayout) {
    free(matLayout);
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatrixLayoutSetAttribute(void *matLayout, int attr, const void *buf, size_t sizeInBytes) {
    LtMatrixLayout *l = (LtMatrixLayout *)matLayout;
    if (!l || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT && sizeInBytes >= sizeof(int32_t)) {
        memcpy(&l->batchCount, buf, sizeof(int32_t));
        return CUBLAS_STATUS_SUCCESS;
    }
    if (attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET && sizeInBytes >= sizeof(int64_t)) {
        memcpy(&l->stridedBatchOffset, buf, sizeof(int64_t));
        return CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulPreferenceCreate(void **pref) {
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    LtPref *p = (LtPref *)calloc(1, sizeof(LtPref));
    if (!p) return CUBLAS_STATUS_ALLOC_FAILED;
    *pref = p;
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulPreferenceDestroy(void *pref) {
    free(pref);
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulPreferenceSetAttribute(void *pref, int attr, const void *buf, size_t sizeInBytes) {
    LtPref *p = (LtPref *)pref;
    if (!p || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == 1 && sizeInBytes >= sizeof(uint64_t)) {
        memcpy(&p->maxWorkspaceBytes, buf, sizeof(uint64_t));
    }
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmulAlgoGetHeuristic(
    void *lightHandle, const void *operationDesc, const void *Adesc, const void *Bdesc,
    const void *Cdesc, const void *Ddesc, const void *preference,
    int requestedAlgoCount, void *heuristicResultsArray, int *returnAlgoCount
) {
    (void)lightHandle; (void)operationDesc; (void)Adesc; (void)Bdesc;
    (void)Cdesc; (void)Ddesc; (void)preference;
    if (!returnAlgoCount) return CUBLAS_STATUS_INVALID_VALUE;
    if (requestedAlgoCount > 0 && heuristicResultsArray) {
        memset(heuristicResultsArray, 0, sizeof(LtHeuristicResult));
        *returnAlgoCount = 1;
    } else {
        *returnAlgoCount = 0;
    }
    return CUBLAS_STATUS_SUCCESS;
}

LT_EXPORT int cublasLtMatmul(
    void *lightHandle,
    const void *computeDesc,
    const void *alpha,
    const void *A, const void *Adesc,
    const void *B, const void *Bdesc,
    const void *beta,
    const void *C, const void *Cdesc,
    void *D, const void *Ddesc,
    const void *algo,
    void *workspace, size_t workspaceSizeInBytes,
    void *stream
) {
    (void)algo; (void)workspace; (void)workspaceSizeInBytes;
    LtHandle *h = (LtHandle *)lightHandle;
    const LtMatmulDesc *cd = (const LtMatmulDesc *)computeDesc;
    const LtMatrixLayout *la = (const LtMatrixLayout *)Adesc;
    const LtMatrixLayout *lb = (const LtMatrixLayout *)Bdesc;
    const LtMatrixLayout *lc = (const LtMatrixLayout *)Cdesc;
    const LtMatrixLayout *ld = (const LtMatrixLayout *)Ddesc;

    if (!h || !h->valid || !g_lt.ready) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!cd || !la || !lb || !lc || !ld || !alpha || !beta || !A || !B || !D)
        return CUBLAS_STATUS_INVALID_VALUE;

    int m = (int)ld->rows;
    int n = (int)ld->cols;
    int k = (cd->transa == 0) ? (int)la->cols : (int)la->rows;

    g_lt.cublasSetStream_v2(h->cublas, stream);
    int compute_arg = (cd->scaleType != 0) ? cd->scaleType : cd->computeType;

    if (D != C && C != NULL) {
        /* Copy C -> D when beta != 0 is unsupported on separate pointer unless D == C; handle zero beta cleanly */
        float b_check = 0.0f;
        if (compute_arg != 2 && compute_arg != 64 && compute_arg != 65) {
            memcpy(&b_check, beta, sizeof(float));
            if (b_check != 0.0f) return CUBLAS_STATUS_NOT_SUPPORTED;
        }
    }

    if (la->batchCount > 1) {
        return g_lt.cublasGemmStridedBatchedEx(
            h->cublas, cd->transa, cd->transb, m, n, k,
            alpha, A, la->dtype, (int)la->ld, (long long)la->stridedBatchOffset,
            B, lb->dtype, (int)lb->ld, (long long)lb->stridedBatchOffset,
            beta, D, ld->dtype, (int)ld->ld, (long long)ld->stridedBatchOffset,
            la->batchCount, compute_arg, 0);
    }

    return g_lt.cublasGemmEx(
        h->cublas, cd->transa, cd->transb, m, n, k,
        alpha, A, la->dtype, (int)la->ld,
        B, lb->dtype, (int)lb->ld,
        beta, D, ld->dtype, (int)ld->ld,
        compute_arg, 0);
}
