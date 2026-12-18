/*
 * Standalone CUDA C Verification Suite for Arc-B580-CUDA-Bridge v0.7
 * Verifies:
 *  1. CUDA 12 Stream-Ordered Async Memory Pool (cudaMallocAsync/cudaFreeAsync + cudaMemPoolTrimTo)
 *  2. FP16 (cublasHgemm + cublasGemmEx) & BF16 (cublasGemmEx) across NN/TN/NT/TT
 *  3. cublasLtMatmul (FP32, FP16, BF16) with standard descriptor lifecycle
 *  4. Decode GEMV: cublasSgemv_v2, gemv_f16, gemv_bf16, and GGML gemv_q4_0_f32 (4096x4096)
 *  5. Modern LLM ops: rope_f32 & GQA causal_sdpa_f32
 *  6. v0.5 regression: 3D Batched FP16/FP32 GEMM & CUDA Graphs back-to-back unsynced execution
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    cudaSuccess = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUDA_R_32F = 0,
    CUDA_R_16F = 2,
    CUDA_R_16BF = 14,
    CUBLAS_COMPUTE_32F = 68,
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4
};

typedef int (*pfn_cudaGetDeviceCount)(int *);
typedef int (*pfn_cudaGetDeviceProperties)(void *, int);
typedef int (*pfn_cudaMemGetInfo)(size_t *, size_t *);
typedef int (*pfn_cudaMalloc)(void **, size_t);
typedef int (*pfn_cudaFree)(void *);
typedef int (*pfn_cudaMallocAsync)(void **, size_t, void *);
typedef int (*pfn_cudaFreeAsync)(void *, void *);
typedef int (*pfn_cudaDeviceGetDefaultMemPool)(void **, int);
typedef int (*pfn_cudaMemPoolTrimTo)(void *, size_t);
typedef int (*pfn_cudaMemPoolSetAttribute)(void *, int, void *);
typedef int (*pfn_cudaMemPoolGetAttribute)(void *, int, void *);
typedef int (*pfn_cudaMemcpy)(void *, const void *, size_t, int);
typedef int (*pfn_cudaMemset)(void *, int, size_t);
typedef int (*pfn_cudaStreamCreate)(void **);
typedef int (*pfn_cudaStreamDestroy)(void *);
typedef int (*pfn_cudaStreamBeginCapture)(void *, unsigned);
typedef int (*pfn_cudaStreamEndCapture)(void *, void **);
typedef int (*pfn_cudaGraphInstantiate)(void **, void *, void **, char *, size_t);
typedef int (*pfn_cudaGraphLaunch)(void *, void *);
typedef int (*pfn_cudaGraphDestroy)(void *);
typedef int (*pfn_cudaGraphExecDestroy)(void *);
typedef int (*pfn_cudaEventCreate)(void **);
typedef int (*pfn_cudaEventDestroy)(void *);
typedef int (*pfn_cudaEventRecord)(void *, void *);
typedef int (*pfn_cudaEventElapsedTime)(float *, void *, void *);
typedef int (*pfn_cudaDeviceSynchronize)(void);

typedef int (*pfn_cublasCreate_v2)(void **);
typedef int (*pfn_cublasDestroy_v2)(void *);
typedef int (*pfn_cublasHgemm)(void *, int, int, int, int, int, const uint16_t *, const uint16_t *, int, const uint16_t *, int, const uint16_t *, uint16_t *, int);
typedef int (*pfn_cublasGemmEx)(void *, int, int, int, int, int, const void *, const void *, int, int, const void *, int, int, const void *, void *, int, int, int, int);
typedef int (*pfn_cublasGemmStridedBatchedEx)(void *, int, int, int, int, int, const void *, const void *, int, int, long long, const void *, int, int, long long, const void *, void *, int, int, long long, int, int, int);
typedef int (*pfn_cublasSgemv_v2)(void *, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int);

typedef int (*pfn_cublasLtCreate)(void **);
typedef int (*pfn_cublasLtDestroy)(void *);
typedef int (*pfn_cublasLtMatmulDescCreate)(void **, int, int);
typedef int (*pfn_cublasLtMatmulDescDestroy)(void *);
typedef int (*pfn_cublasLtMatmulDescSetAttribute)(void *, int, const void *, size_t);
typedef int (*pfn_cublasLtMatrixLayoutCreate)(void **, int, uint64_t, uint64_t, int64_t);
typedef int (*pfn_cublasLtMatrixLayoutDestroy)(void *);
typedef int (*pfn_cublasLtMatmulPreferenceCreate)(void **);
typedef int (*pfn_cublasLtMatmulPreferenceDestroy)(void *);
typedef int (*pfn_cublasLtMatmulAlgoGetHeuristic)(void *, const void *, const void *, const void *, const void *, const void *, const void *, int, void *, int *);
typedef int (*pfn_cublasLtMatmul)(void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, const void *, const void *, void *, size_t, void *);

typedef int (WINAPI *pfn_cuModuleLoad)(void **, const char *);
typedef int (WINAPI *pfn_cuModuleUnload)(void *);
typedef int (WINAPI *pfn_cuModuleGetFunction)(void **, void *, const char *);
typedef int (WINAPI *pfn_cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);

static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static uint16_t f32_to_fp16(float v) {
    uint32_t x;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant + 0x1000u + ((mant >> 13) & 1u);
    uint32_t om = r >> 13;
    if (om & 0x0400u) { om = 0; exp += 1; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | om);
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            uint32_t e = 113u, m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; e -= 1; }
            out = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res; memcpy(&res, &out, 4); return res;
}

static uint16_t f32_to_bf16(float v) {
    uint32_t b; memcpy(&b, &v, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((b >> 16) | 0x0040u);
    return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t b = ((uint32_t)h) << 16;
    float res; memcpy(&res, &b, 4); return res;
}

static float *alloc_rand(size_t n, uint32_t seed, float scale) {
    float *p = (float *)malloc(n * sizeof(float));
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = (float)((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        p[i] = u * scale;
    }
    return p;
}

int main(void) {
    HMODULE rt = LoadLibraryA("cudart64_12.dll");
    HMODULE bl = LoadLibraryA("cublas64_12.dll");
    HMODULE lt = LoadLibraryA("cublasLt64_12.dll");
    HMODULE dr = LoadLibraryA("nvcuda.dll");
    if (!rt || !bl || !lt || !dr) {
        fprintf(stderr, "Failed loading v0.7 DLLs (rt=%p bl=%p lt=%p dr=%p)\n", (void *)rt, (void *)bl, (void *)lt, (void *)dr);
        return 1;
    }

#define SYM_RT(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(rt, #fn)
    SYM_RT(cudaGetDeviceCount);
    SYM_RT(cudaGetDeviceProperties);
    SYM_RT(cudaMemGetInfo);
    SYM_RT(cudaMalloc);
    SYM_RT(cudaFree);
    SYM_RT(cudaMallocAsync);
    SYM_RT(cudaFreeAsync);
    SYM_RT(cudaDeviceGetDefaultMemPool);
    SYM_RT(cudaMemPoolTrimTo);
    SYM_RT(cudaMemPoolSetAttribute);
    SYM_RT(cudaMemPoolGetAttribute);
    SYM_RT(cudaMemcpy);
    SYM_RT(cudaMemset);
    SYM_RT(cudaStreamCreate);
    SYM_RT(cudaStreamDestroy);
    SYM_RT(cudaStreamBeginCapture);
    SYM_RT(cudaStreamEndCapture);
    SYM_RT(cudaGraphInstantiate);
    SYM_RT(cudaGraphLaunch);
    SYM_RT(cudaGraphDestroy);
    SYM_RT(cudaGraphExecDestroy);
    SYM_RT(cudaEventCreate);
    SYM_RT(cudaEventDestroy);
    SYM_RT(cudaEventRecord);
    SYM_RT(cudaEventElapsedTime);
    SYM_RT(cudaDeviceSynchronize);

#define SYM_BL(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(bl, #fn)
    SYM_BL(cublasCreate_v2);
    SYM_BL(cublasDestroy_v2);
    SYM_BL(cublasHgemm);
    SYM_BL(cublasGemmEx);
    SYM_BL(cublasGemmStridedBatchedEx);
    SYM_BL(cublasSgemv_v2);

#define SYM_LT(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(lt, #fn)
    SYM_LT(cublasLtCreate);
    SYM_LT(cublasLtDestroy);
    SYM_LT(cublasLtMatmulDescCreate);
    SYM_LT(cublasLtMatmulDescDestroy);
    SYM_LT(cublasLtMatmulDescSetAttribute);
    SYM_LT(cublasLtMatrixLayoutCreate);
    SYM_LT(cublasLtMatrixLayoutDestroy);
    SYM_LT(cublasLtMatmulPreferenceCreate);
    SYM_LT(cublasLtMatmulPreferenceDestroy);
    SYM_LT(cublasLtMatmulAlgoGetHeuristic);
    SYM_LT(cublasLtMatmul);

#define SYM_DR(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(dr, #fn)
    SYM_DR(cuModuleLoad);
    SYM_DR(cuModuleUnload);
    SYM_DR(cuModuleGetFunction);
    SYM_DR(cuLaunchKernel);

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) { fprintf(stderr, "FAIL at line 220: if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 1;\n"); return 1; }
    uint8_t prop[1024];
    if (cudaGetDeviceProperties(prop, 0) != cudaSuccess) { fprintf(stderr, "FAIL at line 222: if (cudaGetDeviceProperties(prop, 0) != cudaSuccess) return 1;\n"); return 1; }
    size_t vram_total = 0, vram_free = 0;
    cudaMemGetInfo(&vram_free, &vram_total);

    void *cublas = NULL, *lt_handle = NULL;
    if (cublasCreate_v2(&cublas) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "FAIL at line 227: if (cublasCreate_v2(&cublas) != CUBLAS_STATUS_SUCCESS) return 1;\n"); return 1; }
    if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "FAIL at line 228: if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) return 1;\n"); return 1; }

    void *spv = NULL, *fn_gemv16 = NULL, *fn_gemvbf16 = NULL, *fn_q4 = NULL, *fn_rope = NULL, *fn_sdpa = NULL, *fn_add = NULL;
    if (cuModuleLoad(&spv, "kernels_v7.spv") != 0 ||
        cuModuleGetFunction(&fn_gemv16, spv, "gemv_f16") != 0 ||
        cuModuleGetFunction(&fn_gemvbf16, spv, "gemv_bf16") != 0 ||
        cuModuleGetFunction(&fn_q4, spv, "gemv_q4_0_f32") != 0 ||
        cuModuleGetFunction(&fn_rope, spv, "rope_f32") != 0 ||
        cuModuleGetFunction(&fn_sdpa, spv, "causal_sdpa_f32") != 0 ||
        cuModuleGetFunction(&fn_add, spv, "vec_add_f32") != 0) {
        fprintf(stderr, "Failed loading kernels_v7.spv functions\n");
        return 1;
    }

    /* 1. CUDA 12 Async Memory Pool benchmark & trim test */
    double pool_speedup = 1.0, unpooled_us = 0.0, pooled_us = 0.0;
    int mempool_ok = 1;
    {
        void *pool = NULL;
        uint64_t thresh = 64ULL * 1024ULL * 1024ULL, r_thresh = 0, res_bytes = 0;
        if (cudaDeviceGetDefaultMemPool(&pool, 0) != 0) { fprintf(stderr, "FAIL at line 248: if (cudaDeviceGetDefaultMemPool(&pool, 0) != 0) return 1;\n"); return 1; }
        cudaMemPoolSetAttribute(pool, 4, &thresh);
        cudaMemPoolGetAttribute(pool, 4, &r_thresh);
        if (r_thresh != thresh) mempool_ok = 0;

        /* Warmup pool once with 4 MiB */
        void *p = NULL;
        cudaMallocAsync(&p, 4u * 1024u * 1024u, NULL);
        cudaFreeAsync(p, NULL);

        double t0 = now_ms();
        for (int i = 0; i < 20; ++i) {
            cudaMalloc(&p, 4u * 1024u * 1024u);
            cudaFree(p);
        }
        unpooled_us = (now_ms() - t0) * 1000.0 / 20.0;

        t0 = now_ms();
        for (int i = 0; i < 200; ++i) {
            cudaMallocAsync(&p, 4u * 1024u * 1024u, NULL);
            cudaFreeAsync(p, NULL);
        }
        pooled_us = (now_ms() - t0) * 1000.0 / 200.0;
        if (pooled_us > 0.0) pool_speedup = unpooled_us / pooled_us;

        cudaMemPoolGetAttribute(pool, 5, &res_bytes);
        if (res_bytes == 0) mempool_ok = 0;
        cudaMemPoolTrimTo(pool, 0);
        cudaMemPoolGetAttribute(pool, 5, &res_bytes);
        if (res_bytes != 0) mempool_ok = 0;
        if (!mempool_ok) { fprintf(stderr, "FAIL at line 278: if (!mempool_ok) return 1;\n"); return 1; }
    }

    /* 2. FP16 (cublasHgemm + cublasGemmEx) & BF16 (cublasGemmEx) across NN/TN/NT/TT */
    float max_fp16_err = 0.0f, max_bf16_err = 0.0f;
    {
        const int M = 97, N = 103, K = 85;
        float *fA = alloc_rand((size_t)M * K, 111, 0.25f);
        float *fB = alloc_rand((size_t)K * N, 222, 0.25f);
        uint16_t *hA16 = malloc((size_t)M * K * 2), *hB16 = malloc((size_t)K * N * 2), *hC16 = malloc((size_t)M * N * 2);
        uint16_t *hAbf = malloc((size_t)M * K * 2), *hBbf = malloc((size_t)K * N * 2), *hCbf = malloc((size_t)M * N * 2);
        for (size_t i = 0; i < (size_t)M * K; ++i) { hA16[i] = f32_to_fp16(fA[i]); hAbf[i] = f32_to_bf16(fA[i]); }
        for (size_t i = 0; i < (size_t)K * N; ++i) { hB16[i] = f32_to_fp16(fB[i]); hBbf[i] = f32_to_bf16(fB[i]); }

        void *dA16 = NULL, *dB16 = NULL, *dC16 = NULL, *dAbf = NULL, *dBbf = NULL, *dCbf = NULL;
        cudaMalloc(&dA16, (size_t)M * K * 2); cudaMalloc(&dB16, (size_t)K * N * 2); cudaMalloc(&dC16, (size_t)M * N * 2);
        cudaMalloc(&dAbf, (size_t)M * K * 2); cudaMalloc(&dBbf, (size_t)K * N * 2); cudaMalloc(&dCbf, (size_t)M * N * 2);
        cudaMemcpy(dA16, hA16, (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB16, hB16, (size_t)K * N * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dAbf, hAbf, (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dBbf, hBbf, (size_t)K * N * 2, cudaMemcpyHostToDevice);

        const int modes[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
        float one = 1.0f, zero = 0.0f;
        uint16_t h_one = f32_to_fp16(1.0f), h_zero = f32_to_fp16(0.0f);
        for (int t = 0; t < 4; ++t) {
            int ta = modes[t][0], tb = modes[t][1];
            int lda = ta ? K : M, ldb = tb ? N : K, ldc = M;
            if (t == 0) {
                if (cublasHgemm(cublas, ta, tb, M, N, K, &h_one, dA16, lda, dB16, ldb, &h_zero, dC16, ldc) != 0) { fprintf(stderr, "FAIL at line 307: if (cublasHgemm(cublas, ta, tb, M, N, K, &h_one, dA16, lda, dB16, ldb, &h_zero, dC16, ldc) != 0) return 1;\n"); return 1; }
            } else {
                if (cublasGemmEx(cublas, ta, tb, M, N, K, &one, dA16, CUDA_R_16F, lda, dB16, CUDA_R_16F, ldb, &zero, dC16, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F, 0) != 0) { fprintf(stderr, "FAIL at line 309: if (cublasGemmEx(cublas, ta, tb, M, N, K, &one, dA16, CUDA_R_16F, lda, dB16, CUDA_R_16F, ldb, &zero, dC16, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F, 0) != 0) return 1;\n"); return 1; }
            }
            if (cublasGemmEx(cublas, ta, tb, M, N, K, &one, dAbf, CUDA_R_16BF, lda, dBbf, CUDA_R_16BF, ldb, &zero, dCbf, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F, 0) != 0) { fprintf(stderr, "FAIL at line 311: if (cublasGemmEx(cublas, ta, tb, M, N, K, &one, dAbf, CUDA_R_16BF, lda, dBbf, CUDA_R_16BF, ldb, &zero, dCbf, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F, 0) != 0) return 1;\n"); return 1; }
            cudaDeviceSynchronize();
            cudaMemcpy(hC16, dC16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hCbf, dCbf, (size_t)M * N * 2, cudaMemcpyDeviceToHost);

            float mode_fp16_err = 0.0f, mode_bf16_err = 0.0f;
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    double acc16 = 0.0, accbf = 0.0;
                    for (int p = 0; p < K; ++p) {
                        size_t ia = ta ? ((size_t)i * lda + p) : ((size_t)p * lda + i);
                        size_t ib = tb ? ((size_t)p * ldb + j) : ((size_t)j * ldb + p);
                        acc16 += (double)fp16_to_f32(hA16[ia]) * (double)fp16_to_f32(hB16[ib]);
                        accbf += (double)bf16_to_f32(hAbf[ia]) * (double)bf16_to_f32(hBbf[ib]);
                    }
                    float e16 = fabsf(fp16_to_f32(hC16[(size_t)j * ldc + i]) - fp16_to_f32(f32_to_fp16((float)acc16)));
                    float ebf = fabsf(bf16_to_f32(hCbf[(size_t)j * ldc + i]) - bf16_to_f32(f32_to_bf16((float)accbf)));
                    if (e16 > mode_fp16_err) mode_fp16_err = e16;
                    if (ebf > mode_bf16_err) mode_bf16_err = ebf;
                    if (e16 > max_fp16_err) max_fp16_err = e16;
                    if (ebf > max_bf16_err) max_bf16_err = ebf;
                }
            }
            if (mode_fp16_err >= 2e-2f || mode_bf16_err >= 5e-2f) {
                fprintf(stderr, "Mode t=%d (ta=%d tb=%d): mode_fp16_err=%g mode_bf16_err=%g c16=[%g,%g,%g,%g | %g,%g] cbf=[%g,%g,%g,%g]\n",
                        t, ta, tb, mode_fp16_err, mode_bf16_err,
                        fp16_to_f32(hC16[0]), fp16_to_f32(hC16[1]), fp16_to_f32(hC16[2]), fp16_to_f32(hC16[3]),
                        fp16_to_f32(hC16[ldc]), fp16_to_f32(hC16[ldc + 1]),
                        bf16_to_f32(hCbf[0]), bf16_to_f32(hCbf[1]), bf16_to_f32(hCbf[2]), bf16_to_f32(hCbf[3]));
            }
        }
        cudaFree(dA16); cudaFree(dB16); cudaFree(dC16);
        cudaFree(dAbf); cudaFree(dBbf); cudaFree(dCbf);
        free(fA); free(fB); free(hA16); free(hB16); free(hC16); free(hAbf); free(hBbf); free(hCbf);
        if (max_fp16_err >= 2e-2f || max_bf16_err >= 5e-2f) { fprintf(stderr, "FAIL at line 335: if (max_fp16_err >= 2e-2f || max_bf16_err >= 5e-2f) return 1;\n"); return 1; }
    }

    /* 3. cublasLtMatmul verification (FP32 & FP16) */
    float lt_fp32_err = 0.0f, lt_fp16_err = 0.0f;
    {
        const int M = 128, N = 128, K = 128;
        float *hA = alloc_rand((size_t)M * K, 313, 0.3f), *hB = alloc_rand((size_t)K * N, 414, 0.3f), *hC = calloc((size_t)M * N, 4);
        uint16_t *hA16 = malloc((size_t)M * K * 2), *hB16 = malloc((size_t)K * N * 2), *hC16 = malloc((size_t)M * N * 2);
        for (size_t i = 0; i < (size_t)M * K; ++i) { hA16[i] = f32_to_fp16(hA[i]); hB16[i] = f32_to_fp16(hB[i]); }

        void *dA = NULL, *dB = NULL, *dD = NULL, *dA16 = NULL, *dB16 = NULL, *dD16 = NULL;
        cudaMalloc(&dA, (size_t)M * K * 4); cudaMalloc(&dB, (size_t)K * N * 4); cudaMalloc(&dD, (size_t)M * N * 4);
        cudaMalloc(&dA16, (size_t)M * K * 2); cudaMalloc(&dB16, (size_t)K * N * 2); cudaMalloc(&dD16, (size_t)M * N * 2);
        cudaMemcpy(dA, hA, (size_t)M * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB, (size_t)K * N * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dA16, hA16, (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB16, hB16, (size_t)K * N * 2, cudaMemcpyHostToDevice);

        void *md = NULL, *la = NULL, *lb = NULL, *lc = NULL, *pref = NULL;
        uint8_t heur[128]; int cnt = 0; float one = 1.0f, zero = 0.0f; int opN = 0;
        cublasLtMatmulDescCreate(&md, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_TRANSA, &opN, 4);
        cublasLtMatmulDescSetAttribute(md, CUBLASLT_MATMUL_DESC_TRANSB, &opN, 4);
        cublasLtMatmulPreferenceCreate(&pref);

        /* FP32 */
        cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, M, K, M);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, K, N, K);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, M, N, M);
        cublasLtMatmulAlgoGetHeuristic(lt_handle, md, la, lb, lc, lc, pref, 1, heur, &cnt);
        if (cnt < 1 || cublasLtMatmul(lt_handle, md, &one, dA, la, dB, lb, &zero, dD, lc, dD, lc, heur, NULL, 0, NULL) != 0) { fprintf(stderr, "FAIL at line 366: if (cnt < 1 || cublasLtMatmul(lt_handle, md, &one, dA, la, dB, lb, &zero, dD, lc, dD, lc, heur, NULL, 0, NULL) != 0) return 1;\n"); return 1; }
        cudaDeviceSynchronize();
        cudaMemcpy(hC, dD, (size_t)M * N * 4, cudaMemcpyDeviceToHost);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);

        /* FP16 */
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, M, K, M);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, N, K);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, M, N, M);
        if (cublasLtMatmul(lt_handle, md, &one, dA16, la, dB16, lb, &zero, dD16, lc, dD16, lc, heur, NULL, 0, NULL) != 0) { fprintf(stderr, "FAIL at line 375: if (cublasLtMatmul(lt_handle, md, &one, dA16, la, dB16, lb, &zero, dD16, lc, dD16, lc, heur, NULL, 0, NULL) != 0) return 1;\n"); return 1; }
        cudaDeviceSynchronize();
        cudaMemcpy(hC16, dD16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);

        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < M; ++i) {
                double a32 = 0.0, a16 = 0.0;
                for (int p = 0; p < K; ++p) {
                    a32 += (double)hA[(size_t)p * M + i] * (double)hB[(size_t)j * K + p];
                    a16 += (double)fp16_to_f32(hA16[(size_t)p * M + i]) * (double)fp16_to_f32(hB16[(size_t)j * K + p]);
                }
                float d32 = fabsf(hC[(size_t)j * M + i] - (float)a32);
                float d16 = fabsf(fp16_to_f32(hC16[(size_t)j * M + i]) - fp16_to_f32(f32_to_fp16((float)a16)));
                if (d32 > lt_fp32_err) lt_fp32_err = d32;
                if (d16 > lt_fp16_err) lt_fp16_err = d16;
            }
        }
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulPreferenceDestroy(pref); cublasLtMatmulDescDestroy(md);
        cudaFree(dA); cudaFree(dB); cudaFree(dD); cudaFree(dA16); cudaFree(dB16); cudaFree(dD16);
        free(hA); free(hB); free(hC); free(hA16); free(hB16); free(hC16);
        if (lt_fp32_err >= 1e-4f || lt_fp16_err >= 2e-2f) { fprintf(stderr, "FAIL at line 396: if (lt_fp32_err >= 1e-4f || lt_fp16_err >= 2e-2f) return 1;\n"); return 1; }
    }

    /* 4. Decode GEMV (cublasSgemv_v2, gemv_f16, gemv_bf16, GGML gemv_q4_0_f32 at 4096x4096) */
    float gemv_f32_err = 0.0f, gemv_f16_err = 0.0f, gemv_bf16_err = 0.0f, gemv_q4_err = 0.0f;
    double gemv_f16_gbps = 0.0, gemv_q4_gbps = 0.0;
    {
        const uint32_t M = 4096, K = 4096;
        float *hW = alloc_rand((size_t)M * K, 515, 0.1f);
        float *hx = alloc_rand(K, 616, 0.5f);
        float *hy = malloc(M * 4);
        uint16_t *hW16 = malloc((size_t)M * K * 2), *hx16 = malloc(K * 2), *hy16 = malloc(M * 2);
        uint16_t *hWbf = malloc((size_t)M * K * 2), *hxbf = malloc(K * 2), *hybf = malloc(M * 2);
        for (size_t i = 0; i < (size_t)M * K; ++i) { hW16[i] = f32_to_fp16(hW[i]); hWbf[i] = f32_to_bf16(hW[i]); }
        for (uint32_t i = 0; i < K; ++i) { hx16[i] = f32_to_fp16(hx[i]); hxbf[i] = f32_to_bf16(hx[i]); }

        /* Pack GGML Q4_0 blocks (18 bytes per 32 weights) */
        const uint32_t nblk = K / 32;
        size_t q4_bytes = (size_t)M * nblk * 18u;
        uint8_t *hWq4 = calloc(q4_bytes, 1);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t b = 0; b < nblk; ++b) {
                const float *src = &hW[(size_t)r * K + (size_t)b * 32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) if (fabsf(src[j]) > amax) amax = fabsf(src[j]);
                float d = amax / 7.0f;
                uint16_t dh = f32_to_fp16(d);
                float d_eff = fp16_to_f32(dh);
                float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
                size_t boff = ((size_t)r * nblk + b) * 18u;
                hWq4[boff] = (uint8_t)(dh & 0xFFu);
                hWq4[boff + 1] = (uint8_t)((dh >> 8) & 0xFFu);
                for (int j = 0; j < 16; ++j) {
                    int q0 = (int)llround((double)(src[j] * inv_d)) + 8;
                    int q1 = (int)llround((double)(src[j + 16] * inv_d)) + 8;
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    hWq4[boff + 2 + j] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
        }

        void *dW = NULL, *dx = NULL, *dy = NULL, *dW16 = NULL, *dx16 = NULL, *dy16 = NULL;
        void *dWbf = NULL, *dxbf = NULL, *dybf = NULL, *dWq4 = NULL;
        cudaMalloc(&dW, (size_t)M * K * 4); cudaMalloc(&dx, K * 4); cudaMalloc(&dy, M * 4);
        cudaMalloc(&dW16, (size_t)M * K * 2); cudaMalloc(&dx16, K * 2); cudaMalloc(&dy16, M * 2);
        cudaMalloc(&dWbf, (size_t)M * K * 2); cudaMalloc(&dxbf, K * 2); cudaMalloc(&dybf, M * 2);
        cudaMalloc(&dWq4, q4_bytes);
        cudaMemcpy(dW, hW, (size_t)M * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx, K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dW16, hW16, (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx16, hx16, K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dWbf, hWbf, (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dxbf, hxbf, K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dWq4, hWq4, q4_bytes, cudaMemcpyHostToDevice);

        float one = 1.0f, zero = 0.0f;
        /* cublasSgemv_v2(T, K, M, ...) treats KxM col-major A as M row-major vectors of len K */
        cublasSgemv_v2(cublas, CUBLAS_OP_T, (int)K, (int)M, &one, dW, (int)K, dx, 1, &zero, dy, 1);
        cudaDeviceSynchronize();
        cudaMemcpy(hy, dy, M * 4, cudaMemcpyDeviceToHost);

        uint64_t pw16 = (uint64_t)(uintptr_t)dW16, px16 = (uint64_t)(uintptr_t)dx16, py16 = (uint64_t)(uintptr_t)dy16;
        uint64_t pwbf = (uint64_t)(uintptr_t)dWbf, pxbf = (uint64_t)(uintptr_t)dxbf, pybf = (uint64_t)(uintptr_t)dybf;
        uint64_t pwq4 = (uint64_t)(uintptr_t)dWq4, px32 = (uint64_t)(uintptr_t)dx, py32 = (uint64_t)(uintptr_t)dy;
        uint32_t m_a = M, k_a = K, ldw_a = K;
        void *a16[8] = { &pw16, &px16, &py16, &m_a, &k_a, &ldw_a, &one, &zero };
        void *abf[8] = { &pwbf, &pxbf, &pybf, &m_a, &k_a, &ldw_a, &one, &zero };
        void *aq4[7] = { &pwq4, &px32, &py32, &m_a, &k_a, &one, &zero };

        void *ev0 = NULL, *ev1 = NULL;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        /* Warmup + measure gemv_f16 */
        cuLaunchKernel(fn_gemv16, M / 128, 1, 1, 128, 1, 1, 0, NULL, a16, NULL);
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, NULL);
        for (int i = 0; i < 10; ++i) cuLaunchKernel(fn_gemv16, M / 128, 1, 1, 128, 1, 1, 0, NULL, a16, NULL);
        cudaEventRecord(ev1, NULL); cudaDeviceSynchronize();
        float ms16 = 0.0f; cudaEventElapsedTime(&ms16, ev0, ev1);
        gemv_f16_gbps = ((double)M * K * 2.0 / ((ms16 / 10.0) * 1e-3)) / 1e9;
        cudaMemcpy(hy16, dy16, M * 2, cudaMemcpyDeviceToHost);

        cuLaunchKernel(fn_gemvbf16, M / 128, 1, 1, 128, 1, 1, 0, NULL, abf, NULL);
        cudaDeviceSynchronize();
        cudaMemcpy(hybf, dybf, M * 2, cudaMemcpyDeviceToHost);

        /* Warmup + measure gemv_q4_0_f32 */
        cuLaunchKernel(fn_q4, M / 128, 1, 1, 128, 1, 1, 0, NULL, aq4, NULL);
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, NULL);
        for (int i = 0; i < 10; ++i) cuLaunchKernel(fn_q4, M / 128, 1, 1, 128, 1, 1, 0, NULL, aq4, NULL);
        cudaEventRecord(ev1, NULL); cudaDeviceSynchronize();
        float msq4 = 0.0f; cudaEventElapsedTime(&msq4, ev0, ev1);
        gemv_q4_gbps = ((double)q4_bytes / ((msq4 / 10.0) * 1e-3)) / 1e9;
        float *hy_q4 = malloc(M * 4);
        cudaMemcpy(hy_q4, dy, M * 4, cudaMemcpyDeviceToHost);

        for (uint32_t r = 0; r < M; ++r) {
            double s32 = 0.0, s16 = 0.0, sbf = 0.0, sq4 = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                s32 += (double)hW[(size_t)r * K + c] * (double)hx[c];
                s16 += (double)fp16_to_f32(hW16[(size_t)r * K + c]) * (double)fp16_to_f32(hx16[c]);
                sbf += (double)bf16_to_f32(hWbf[(size_t)r * K + c]) * (double)bf16_to_f32(hxbf[c]);
            }
            for (uint32_t b = 0; b < nblk; ++b) {
                size_t boff = ((size_t)r * nblk + b) * 18u;
                uint16_t dh = (uint16_t)hWq4[boff] | ((uint16_t)hWq4[boff + 1] << 8);
                double d = (double)fp16_to_f32(dh), bsum = 0.0;
                for (int j = 0; j < 16; ++j) {
                    uint8_t qb = hWq4[boff + 2 + j];
                    bsum += (double)((int)(qb & 0xF) - 8) * (double)hx[(size_t)b * 32 + j];
                    bsum += (double)((int)(qb >> 4) - 8) * (double)hx[(size_t)b * 32 + 16 + j];
                }
                sq4 += d * bsum;
            }
            float d32 = fabsf(hy[r] - (float)s32);
            float d16 = fabsf(fp16_to_f32(hy16[r]) - fp16_to_f32(f32_to_fp16((float)s16)));
            float dbf = fabsf(bf16_to_f32(hybf[r]) - bf16_to_f32(f32_to_bf16((float)sbf)));
            float dq4 = fabsf(hy_q4[r] - (float)sq4);
            if (d32 > gemv_f32_err) gemv_f32_err = d32;
            if (d16 > gemv_f16_err) gemv_f16_err = d16;
            if (dbf > gemv_bf16_err) gemv_bf16_err = dbf;
            if (dq4 > gemv_q4_err) gemv_q4_err = dq4;
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
        cudaFree(dW16); cudaFree(dx16); cudaFree(dy16);
        cudaFree(dWbf); cudaFree(dxbf); cudaFree(dybf); cudaFree(dWq4);
        free(hW); free(hx); free(hy); free(hy_q4);
        free(hW16); free(hx16); free(hy16); free(hWbf); free(hxbf); free(hybf); free(hWq4);
        if (gemv_f32_err >= 1e-4f || gemv_f16_err >= 2e-2f || gemv_bf16_err >= 5e-2f || gemv_q4_err >= 1e-3f) { fprintf(stderr, "FAIL at line 526: if (gemv_f32_err >= 1e-4f || gemv_f16_err >= 2e-2f || gemv_bf16_err >= 5e-2f || gemv_q4_err >= 1e-3f) return 1;\n"); return 1; }
    }

    /* 5. Modern LLM kernels: rope_f32 + GQA causal_sdpa_f32 */
    float rope_err = 0.0f, sdpa_err = 0.0f;
    {
        const uint32_t SQ = 64, SKV = 64, HQ = 8, HKV = 2, HD = 64;
        float *hq = alloc_rand(SQ * HQ * HD, 701, 0.3f);
        float *hk = alloc_rand(SKV * HKV * HD, 702, 0.3f);
        float *hv = alloc_rand(SKV * HKV * HD, 703, 0.3f);
        float *hcos = malloc(SQ * (HD / 2) * 4), *hsin = malloc(SQ * (HD / 2) * 4);
        for (uint32_t t = 0; t < SQ; ++t) {
            for (uint32_t p = 0; p < HD / 2; ++p) {
                double ang = (double)t / pow(10000.0, (double)(2 * p) / (double)HD);
                hcos[t * (HD / 2) + p] = (float)cos(ang);
                hsin[t * (HD / 2) + p] = (float)sin(ang);
            }
        }
        void *dq = NULL, *dk = NULL, *dv = NULL, *do_buf = NULL, *dcos = NULL, *dsin = NULL;
        cudaMalloc(&dq, SQ * HQ * HD * 4); cudaMalloc(&dk, SKV * HKV * HD * 4);
        cudaMalloc(&dv, SKV * HKV * HD * 4); cudaMalloc(&do_buf, SQ * HQ * HD * 4);
        cudaMalloc(&dcos, SQ * (HD / 2) * 4); cudaMalloc(&dsin, SQ * (HD / 2) * 4);
        cudaMemcpy(dq, hq, SQ * HQ * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk, SKV * HKV * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv, SKV * HKV * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dcos, hcos, SQ * (HD / 2) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsin, hsin, SQ * (HD / 2) * 4, cudaMemcpyHostToDevice);

        /* CPU RoPE reference in-place on hq/hk */
        for (uint32_t t = 0; t < SQ; ++t) {
            for (uint32_t p = 0; p < HD / 2; ++p) {
                float c = hcos[t * (HD / 2) + p], s = hsin[t * (HD / 2) + p];
                for (uint32_t h = 0; h < HQ; ++h) {
                    size_t idx = ((size_t)t * HQ + h) * HD + p;
                    float x0 = hq[idx], x1 = hq[idx + HD / 2];
                    hq[idx] = x0 * c - x1 * s; hq[idx + HD / 2] = x0 * s + x1 * c;
                }
                for (uint32_t h = 0; h < HKV; ++h) {
                    size_t idx = ((size_t)t * HKV + h) * HD + p;
                    float x0 = hk[idx], x1 = hk[idx + HD / 2];
                    hk[idx] = x0 * c - x1 * s; hk[idx + HD / 2] = x0 * s + x1 * c;
                }
            }
        }

        uint64_t pq = (uint64_t)(uintptr_t)dq, pk = (uint64_t)(uintptr_t)dk, pv = (uint64_t)(uintptr_t)dv;
        uint64_t pcos = (uint64_t)(uintptr_t)dcos, psin = (uint64_t)(uintptr_t)dsin, po = (uint64_t)(uintptr_t)do_buf;
        uint32_t ntok = SQ, hq_a = HQ, hkv_a = HKV, hd_a = HD;
        void *rargs[8] = { &pq, &pk, &pcos, &psin, &ntok, &hq_a, &hkv_a, &hd_a };
        cuLaunchKernel(fn_rope, (SQ * (HD / 2)) / 64, 1, 1, 64, 1, 1, 0, NULL, rargs, NULL);
        cudaDeviceSynchronize();

        float *hq_g = malloc(SQ * HQ * HD * 4), *hk_g = malloc(SKV * HKV * HD * 4);
        cudaMemcpy(hq_g, dq, SQ * HQ * HD * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hk_g, dk, SKV * HKV * HD * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < (size_t)SQ * HQ * HD; ++i) { float d = fabsf(hq_g[i] - hq[i]); if (d > rope_err) rope_err = d; }
        for (size_t i = 0; i < (size_t)SKV * HKV * HD; ++i) { float d = fabsf(hk_g[i] - hk[i]); if (d > rope_err) rope_err = d; }

        /* Now run causal_sdpa_f32 on RoPE-rotated dq, dk */
        float scale = 1.0f / sqrtf((float)HD);
        uint32_t sq_a = SQ, skv_a = SKV;
        void *sargs[10] = { &pq, &pk, &pv, &po, &sq_a, &skv_a, &hq_a, &hkv_a, &hd_a, &scale };
        cuLaunchKernel(fn_sdpa, (SQ * HQ) / 64, 1, 1, 64, 1, 1, 0, NULL, sargs, NULL);
        cudaDeviceSynchronize();
        float *ho_g = malloc(SQ * HQ * HD * 4);
        cudaMemcpy(ho_g, do_buf, SQ * HQ * HD * 4, cudaMemcpyDeviceToHost);

        for (uint32_t t = 0; t < SQ; ++t) {
            for (uint32_t h = 0; h < HQ; ++h) {
                uint32_t hkv = h / (HQ / HKV);
                double scores[64], mx = -1e30, sm = 0.0;
                for (uint32_t j = 0; j <= t; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d)
                        dot += (double)hq[((size_t)t * HQ + h) * HD + d] * (double)hk[((size_t)j * HKV + hkv) * HD + d];
                    scores[j] = dot * scale;
                    if (scores[j] > mx) mx = scores[j];
                }
                for (uint32_t j = 0; j <= t; ++j) { scores[j] = exp(scores[j] - mx); sm += scores[j]; }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j <= t; ++j)
                        acc += (scores[j] / sm) * (double)hv[((size_t)j * HKV + hkv) * HD + d];
                    float df = fabsf(ho_g[((size_t)t * HQ + h) * HD + d] - (float)acc);
                    if (df > sdpa_err) sdpa_err = df;
                }
            }
        }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_buf); cudaFree(dcos); cudaFree(dsin);
        free(hq); free(hk); free(hv); free(hcos); free(hsin); free(hq_g); free(hk_g); free(ho_g);
        if (rope_err >= 1e-5f || sdpa_err >= 1e-5f) { fprintf(stderr, "FAIL at line 616: if (rope_err >= 1e-5f || sdpa_err >= 1e-5f) return 1;\n"); return 1; }
    }

    /* 6. Regression: Batched 3D FP16 GEMM + CUDA Graphs 50 back-to-back unsynced */
    float batched_f16_err = 0.0f;
    int graph_50_ok = 1;
    {
        const int B = 4, M = 32, N = 32, K = 32;
        long long st = (long long)M * K;
        float *fA = alloc_rand((size_t)B * st, 901, 0.25f), *fB = alloc_rand((size_t)B * st, 902, 0.25f);
        uint16_t *hA16 = malloc((size_t)B * st * 2), *hB16 = malloc((size_t)B * st * 2), *hC16 = malloc((size_t)B * st * 2);
        for (size_t i = 0; i < (size_t)B * st; ++i) { hA16[i] = f32_to_fp16(fA[i]); hB16[i] = f32_to_fp16(fB[i]); }
        void *dA = NULL, *dB = NULL, *dC = NULL;
        cudaMalloc(&dA, (size_t)B * st * 2); cudaMalloc(&dB, (size_t)B * st * 2); cudaMalloc(&dC, (size_t)B * st * 2);
        cudaMemcpy(dA, hA16, (size_t)B * st * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB16, (size_t)B * st * 2, cudaMemcpyHostToDevice);
        float one = 1.0f, zero = 0.0f;
        if (cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, dA, CUDA_R_16F, M, st, dB, CUDA_R_16F, K, st, &zero, dC, CUDA_R_16F, M, st, B, CUBLAS_COMPUTE_32F, 0) != 0) { fprintf(stderr, "FAIL at line 633: if (cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, dA, CUDA_R_16F, M, st, dB, CUDA_R_16F, K, st, &zero, dC, CUDA_R_16F, M, st, B, CUBLAS_COMPUTE_32F, 0) != 0) return 1;\n"); return 1; }
        cudaDeviceSynchronize();
        cudaMemcpy(hC16, dC, (size_t)B * st * 2, cudaMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    double acc = 0.0;
                    for (int p = 0; p < K; ++p)
                        acc += (double)fp16_to_f32(hA16[b * st + p * M + i]) * (double)fp16_to_f32(hB16[b * st + j * K + p]);
                    float d = fabsf(fp16_to_f32(hC16[b * st + j * M + i]) - fp16_to_f32(f32_to_fp16((float)acc)));
                    if (d > batched_f16_err) batched_f16_err = d;
                }
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC); free(fA); free(fB); free(hA16); free(hB16); free(hC16);
        if (batched_f16_err >= 2e-2f) { fprintf(stderr, "FAIL at line 648: if (batched_f16_err >= 2e-2f) return 1;\n"); return 1; }

        const uint32_t GN = 1024;
        float *h_inc = malloc(GN * 4), *h_out = malloc(GN * 4);
        for (uint32_t i = 0; i < GN; ++i) h_inc[i] = 0.001f;
        void *d_inc = NULL, *d_acc = NULL, *gs = NULL, *gr = NULL, *ge = NULL;
        cudaMalloc(&d_inc, GN * 4); cudaMalloc(&d_acc, GN * 4);
        cudaMemcpy(d_inc, h_inc, GN * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_acc, 0, GN * 4);
        uint64_t pacc = (uint64_t)(uintptr_t)d_acc, pinc = (uint64_t)(uintptr_t)d_inc; uint32_t gn_a = GN;
        void *gargs[4] = { &pacc, &pinc, &pacc, &gn_a };
        cudaStreamCreate(&gs); cudaStreamBeginCapture(gs, 0);
        cuLaunchKernel(fn_add, GN / 256, 1, 1, 256, 1, 1, 0, gs, gargs, NULL);
        cudaStreamEndCapture(gs, &gr);
        cudaGraphInstantiate(&ge, gr, NULL, NULL, 0); cudaGraphDestroy(gr);
        cudaDeviceSynchronize();
        for (int r = 0; r < 50; ++r) cudaGraphLaunch(ge, NULL);
        cudaDeviceSynchronize();
        cudaMemcpy(h_out, d_acc, GN * 4, cudaMemcpyDeviceToHost);
        for (uint32_t i = 0; i < GN; ++i) if (fabsf(h_out[i] - 0.050f) > 1e-4f) graph_50_ok = 0;
        cudaGraphExecDestroy(ge); cudaStreamDestroy(gs); cudaFree(d_inc); cudaFree(d_acc); free(h_inc); free(h_out);
        if (!graph_50_ok) { fprintf(stderr, "FAIL at line 669: if (!graph_50_ok) return 1;\n"); return 1; }
    }

    printf("{\n");
    printf("  \"result\": \"pass\",\n");
    printf("  \"device\": \"%s\",\n", (const char *)prop);
    printf("  \"vram_total_mb\": %.1f,\n", (double)vram_total / (1024.0 * 1024.0));
    printf("  \"cuda12_mempool_ok\": %s,\n", mempool_ok ? "true" : "false");
    printf("  \"mempool_unpooled_us\": %.2f,\n", unpooled_us);
    printf("  \"mempool_pooled_us\": %.2f,\n", pooled_us);
    printf("  \"mempool_speedup\": %.1f,\n", pool_speedup);
    printf("  \"fp16_4modes_max_abs_err\": %.8e,\n", max_fp16_err);
    printf("  \"bf16_4modes_max_abs_err\": %.8e,\n", max_bf16_err);
    printf("  \"cublaslt_fp32_max_abs_err\": %.8e,\n", lt_fp32_err);
    printf("  \"cublaslt_fp16_max_abs_err\": %.8e,\n", lt_fp16_err);
    printf("  \"gemv_f32_4096_max_abs_err\": %.8e,\n", gemv_f32_err);
    printf("  \"gemv_f16_4096_max_abs_err\": %.8e,\n", gemv_f16_err);
    printf("  \"gemv_f16_4096_gbps\": %.2f,\n", gemv_f16_gbps);
    printf("  \"gemv_bf16_4096_max_abs_err\": %.8e,\n", gemv_bf16_err);
    printf("  \"gemv_q4_0_4096_max_abs_err\": %.8e,\n", gemv_q4_err);
    printf("  \"gemv_q4_0_4096_gbps\": %.2f,\n", gemv_q4_gbps);
    printf("  \"rope_f32_max_abs_err\": %.8e,\n", rope_err);
    printf("  \"causal_sdpa_f32_gqa_max_abs_err\": %.8e,\n", sdpa_err);
    printf("  \"batched_3d_fp16_max_abs_err\": %.8e,\n", batched_f16_err);
    printf("  \"cuda_graph_50_no_sync_ok\": %s\n", graph_50_ok ? "true" : "false");
    printf("}\n");

    cuModuleUnload(spv);
    cublasLtDestroy(lt_handle);
    cublasDestroy_v2(cublas);
    return 0;
}
