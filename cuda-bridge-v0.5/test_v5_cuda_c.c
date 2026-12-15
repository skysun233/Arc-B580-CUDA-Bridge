/*
 * Standalone CUDA C Verification Suite for Arc-B580-CUDA-Bridge v0.5
 * Verifies:
 *  1. Interior device pointer cudaMemcpy (HtoD/DtoH/DtoD/cudaMemcpyDefault) & cudaMemset at offsets
 *  2. Non-multiple-of-64 strided cublasSgemm_v2 across NN/TN/NT/TT + sentinel check
 *  3. 3D single-launch cublasSgemmStridedBatched (batchCount=8, 64x64x64) + broadcast strideB=0 check
 *  4. fused_add_rmsnorm_f32 correctness vs CPU double reference
 *  5. Cross-stream cudaStreamWaitEvent ordering
 *  6. Transformer block [seq=64, d=512, ff=1024]: Eager Unfused vs Eager Fused vs CUDA Graph Fused
 *     (including cudaGraphDestroy BEFORE cudaGraphLaunch refcounted lifetime test)
 *  7. 50-node micro-dispatch benchmark: Eager vs CUDA Graph us/node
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
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1
};

typedef int (*pfn_cudaGetDeviceCount)(int *);
typedef int (*pfn_cudaGetDeviceProperties)(void *, int);
typedef int (*pfn_cudaMemGetInfo)(size_t *, size_t *);
typedef int (*pfn_cudaMalloc)(void **, size_t);
typedef int (*pfn_cudaFree)(void *);
typedef int (*pfn_cudaMemcpy)(void *, const void *, size_t, int);
typedef int (*pfn_cudaMemset)(void *, int, size_t);
typedef int (*pfn_cudaStreamCreate)(void **);
typedef int (*pfn_cudaStreamDestroy)(void *);
typedef int (*pfn_cudaStreamSynchronize)(void *);
typedef int (*pfn_cudaStreamWaitEvent)(void *, void *, unsigned);
typedef int (*pfn_cudaStreamBeginCapture)(void *, unsigned);
typedef int (*pfn_cudaStreamEndCapture)(void *, void **);
typedef int (*pfn_cudaStreamIsCapturing)(void *, int *);
typedef int (*pfn_cudaGraphInstantiate)(void **, void *, void **, char *, size_t);
typedef int (*pfn_cudaGraphLaunch)(void *, void *);
typedef int (*pfn_cudaGraphDestroy)(void *);
typedef int (*pfn_cudaGraphExecDestroy)(void *);
typedef int (*pfn_cudaEventCreate)(void **);
typedef int (*pfn_cudaEventDestroy)(void *);
typedef int (*pfn_cudaEventRecord)(void *, void *);
typedef int (*pfn_cudaEventSynchronize)(void *);
typedef int (*pfn_cudaEventElapsedTime)(float *, void *, void *);
typedef int (*pfn_cudaDeviceSynchronize)(void);

typedef int (*pfn_cublasCreate_v2)(void **);
typedef int (*pfn_cublasDestroy_v2)(void *);
typedef int (*pfn_cublasSetStream_v2)(void *, void *);
typedef int (*pfn_cublasSgemm_v2)(void *, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int);
typedef int (*pfn_cublasSgemmStridedBatched)(void *, int, int, int, int, int, const float *, const float *, int, long long, const float *, int, long long, const float *, float *, int, long long, int);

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

static void cpu_matmul(const float *A, int aT, const float *B, int bT, float *C,
                       int M, int N, int K, float alpha, float beta) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int p = 0; p < K; ++p) {
                double av = aT ? (double)A[(size_t)p * M + i] : (double)A[(size_t)i * K + p];
                double bv = bT ? (double)B[(size_t)j * K + p] : (double)B[(size_t)p * N + j];
                acc += av * bv;
            }
            double prev = (beta == 0.0f) ? 0.0 : (double)beta * (double)C[(size_t)i * N + j];
            C[(size_t)i * N + j] = (float)(alpha * acc + prev);
        }
    }
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

typedef struct {
    void *cublas;
    pfn_cublasSetStream_v2 cublasSetStream_v2;
    pfn_cublasSgemm_v2 cublasSgemm_v2;
    pfn_cuLaunchKernel cuLaunchKernel;
    void *fn_rms;
    void *fn_fused_rms;
    void *fn_soft;
    void *fn_silu;
    void *fn_add;
    uint32_t seq, d, ff;
    void *dx, *dnw1, *dwq, *dwk, *dwv, *dwo, *dnw2, *dwg, *dwu, *dwd;
    void *dxn, *dq, *dk, *dv, *dscores, *dattn, *dctx, *dout1, *dh, *dfg, *dfu, *dff, *dy;
} TransformerCtx;

static void run_transformer_layer(TransformerCtx *tc, int fused, void *stream) {
    float one = 1.0f, zero = 0.0f, eps = 1e-6f;
    float attn_scale = 1.0f / sqrtf((float)tc->d);
    uint32_t rows = tc->seq, cols = tc->d, scols = tc->seq;
    uint32_t nd = tc->seq * tc->d, nff = tc->seq * tc->ff;

    tc->cublasSetStream_v2(tc->cublas, stream);

    uint64_t p_in = (uint64_t)(uintptr_t)tc->dx;
    uint64_t p_w1 = (uint64_t)(uintptr_t)tc->dnw1;
    uint64_t p_xn = (uint64_t)(uintptr_t)tc->dxn;
    void *args_rms1[6] = { &p_in, &p_w1, &p_xn, &rows, &cols, &eps };
    tc->cuLaunchKernel(tc->fn_rms, 1, 1, 1, rows, 1, 1, 0, stream, args_rms1, NULL);

    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwq, (int)tc->d, (const float *)tc->dxn, (int)tc->d, &zero, (float *)tc->dq, (int)tc->d);
    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwk, (int)tc->d, (const float *)tc->dxn, (int)tc->d, &zero, (float *)tc->dk, (int)tc->d);
    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwv, (int)tc->d, (const float *)tc->dxn, (int)tc->d, &zero, (float *)tc->dv, (int)tc->d);

    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)tc->seq, (int)tc->seq, (int)tc->d, &attn_scale, (const float *)tc->dk, (int)tc->d, (const float *)tc->dq, (int)tc->d, &zero, (float *)tc->dscores, (int)tc->seq);

    uint64_t p_sc = (uint64_t)(uintptr_t)tc->dscores, p_at = (uint64_t)(uintptr_t)tc->dattn;
    void *args_soft[4] = { &p_sc, &p_at, &rows, &scols };
    tc->cuLaunchKernel(tc->fn_soft, 1, 1, 1, rows, 1, 1, 0, stream, args_soft, NULL);

    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->seq, &one, (const float *)tc->dv, (int)tc->d, (const float *)tc->dattn, (int)tc->seq, &zero, (float *)tc->dctx, (int)tc->d);
    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwo, (int)tc->d, (const float *)tc->dctx, (int)tc->d, &zero, (float *)tc->dout1, (int)tc->d);

    uint64_t p_b1 = (uint64_t)(uintptr_t)tc->dout1;
    uint64_t p_h = (uint64_t)(uintptr_t)tc->dh;
    uint64_t p_w2 = (uint64_t)(uintptr_t)tc->dnw2;
    if (fused) {
        void *args_fused[8] = { &p_in, &p_b1, &p_w2, &p_xn, &p_h, &rows, &cols, &eps };
        tc->cuLaunchKernel(tc->fn_fused_rms, 1, 1, 1, rows, 1, 1, 0, stream, args_fused, NULL);
    } else {
        void *args_add1[4] = { &p_in, &p_b1, &p_h, &nd };
        tc->cuLaunchKernel(tc->fn_add, nd / 256, 1, 1, 256, 1, 1, 0, stream, args_add1, NULL);
        void *args_rms2[6] = { &p_h, &p_w2, &p_xn, &rows, &cols, &eps };
        tc->cuLaunchKernel(tc->fn_rms, 1, 1, 1, rows, 1, 1, 0, stream, args_rms2, NULL);
    }

    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->ff, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwg, (int)tc->ff, (const float *)tc->dxn, (int)tc->d, &zero, (float *)tc->dfg, (int)tc->ff);
    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->ff, (int)tc->seq, (int)tc->d, &one, (const float *)tc->dwu, (int)tc->ff, (const float *)tc->dxn, (int)tc->d, &zero, (float *)tc->dfu, (int)tc->ff);

    uint64_t p_g = (uint64_t)(uintptr_t)tc->dfg, p_u = (uint64_t)(uintptr_t)tc->dfu, p_ff = (uint64_t)(uintptr_t)tc->dff;
    void *args_silu[4] = { &p_g, &p_u, &p_ff, &nff };
    tc->cuLaunchKernel(tc->fn_silu, nff / 256, 1, 1, 256, 1, 1, 0, stream, args_silu, NULL);

    tc->cublasSgemm_v2(tc->cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)tc->d, (int)tc->seq, (int)tc->ff, &one, (const float *)tc->dwd, (int)tc->d, (const float *)tc->dff, (int)tc->ff, &zero, (float *)tc->dout1, (int)tc->d);

    uint64_t p_y = (uint64_t)(uintptr_t)tc->dy;
    void *args_add2[4] = { &p_h, &p_b1, &p_y, &nd };
    tc->cuLaunchKernel(tc->fn_add, nd / 256, 1, 1, 256, 1, 1, 0, stream, args_add2, NULL);
}

int main(void) {
    HMODULE rt = LoadLibraryA("arc_cudart_v5.dll");
    HMODULE bl = LoadLibraryA("arc_cublas_v5.dll");
    HMODULE dr = LoadLibraryA("arc_cuda_v5.dll");
    if (!rt || !bl || !dr) {
        fprintf(stderr, "Failed loading v0.5 DLLs (rt=%p bl=%p dr=%p)\n", (void *)rt, (void *)bl, (void *)dr);
        return 1;
    }

#define SYM_RT(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(rt, #fn)
    SYM_RT(cudaGetDeviceCount);
    SYM_RT(cudaGetDeviceProperties);
    SYM_RT(cudaMemGetInfo);
    SYM_RT(cudaMalloc);
    SYM_RT(cudaFree);
    SYM_RT(cudaMemcpy);
    SYM_RT(cudaMemset);
    SYM_RT(cudaStreamCreate);
    SYM_RT(cudaStreamDestroy);
    SYM_RT(cudaStreamSynchronize);
    SYM_RT(cudaStreamWaitEvent);
    SYM_RT(cudaStreamBeginCapture);
    SYM_RT(cudaStreamEndCapture);
    SYM_RT(cudaStreamIsCapturing);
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
    SYM_BL(cublasSetStream_v2);
    SYM_BL(cublasSgemm_v2);
    SYM_BL(cublasSgemmStridedBatched);

#define SYM_DR(fn) pfn_##fn fn = (pfn_##fn)(uintptr_t)GetProcAddress(dr, #fn)
    SYM_DR(cuModuleLoad);
    SYM_DR(cuModuleUnload);
    SYM_DR(cuModuleGetFunction);
    SYM_DR(cuLaunchKernel);

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        fprintf(stderr, "cudaGetDeviceCount failed\n");
        return 1;
    }

    uint8_t prop[1024];
    if (cudaGetDeviceProperties(prop, 0) != cudaSuccess) return 1;
    size_t vram_total = 0, vram_free = 0;
    if (cudaMemGetInfo(&vram_free, &vram_total) != cudaSuccess) return 1;

    void *cublas = NULL;
    if (cublasCreate_v2(&cublas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate_v2 failed\n");
        return 1;
    }

    void *spv = NULL, *fn_rms = NULL, *fn_fused_rms = NULL, *fn_soft = NULL, *fn_silu = NULL, *fn_add = NULL;
    if (cuModuleLoad(&spv, "kernels_v5.spv") != 0 ||
        cuModuleGetFunction(&fn_rms, spv, "rmsnorm_f32") != 0 ||
        cuModuleGetFunction(&fn_fused_rms, spv, "fused_add_rmsnorm_f32") != 0 ||
        cuModuleGetFunction(&fn_soft, spv, "softmax_f32") != 0 ||
        cuModuleGetFunction(&fn_silu, spv, "silu_mul_f32") != 0 ||
        cuModuleGetFunction(&fn_add, spv, "vec_add_f32") != 0) {
        fprintf(stderr, "Failed loading kernels_v5.spv functions\n");
        return 1;
    }

    /* 1. Interior device pointer check */
    int interior_ok = 1;
    {
        uint8_t *d_buf = NULL, h_in[64], h_out[256];
        for (int i = 0; i < 64; ++i) h_in[i] = (uint8_t)(0x40 + i);
        if (cudaMalloc((void **)&d_buf, 256) != cudaSuccess) return 1;
        if (cudaMemset(d_buf, 0xAA, 256) != cudaSuccess) return 1;
        if (cudaMemset(d_buf + 32, 0x55, 64) != cudaSuccess) return 1;
        if (cudaMemcpy(d_buf + 96, h_in, 64, cudaMemcpyDefault) != cudaSuccess) return 1;
        if (cudaMemcpy(d_buf + 176, d_buf + 96, 64, cudaMemcpyDefault) != cudaSuccess) return 1;
        if (cudaMemcpy(h_out, d_buf, 256, cudaMemcpyDefault) != cudaSuccess) return 1;
        for (int i = 0; i < 32; ++i) if (h_out[i] != 0xAA) interior_ok = 0;
        for (int i = 32; i < 96; ++i) if (h_out[i] != 0x55) interior_ok = 0;
        for (int i = 0; i < 64; ++i) if (h_out[96 + i] != h_in[i] || h_out[176 + i] != h_in[i]) interior_ok = 0;
        for (int i = 240; i < 256; ++i) if (h_out[i] != 0xAA) interior_ok = 0;
        cudaFree(d_buf);
        if (!interior_ok) return 1;
    }

    /* 2. Non-multiple-of-64 strided SGEMM across NN/TN/NT/TT + sentinel */
    float max_gemm_err = 0.0f;
    int sentinel_ok = 1;
    {
        const int M = 137, N = 193, K = 115;
        const int PAD_A = 160, PAD_B = 208, PAD_C = 160;
        const int cols_A = 160, cols_B = 208, cols_C = 200;
        const float SENTINEL = -777.25f;

        float *hA = alloc_rand((size_t)PAD_A * cols_A, 101, 0.5f);
        float *hB = alloc_rand((size_t)PAD_B * cols_B, 202, 0.5f);
        float *hC_init = (float *)malloc((size_t)PAD_C * cols_C * sizeof(float));
        float *hC = (float *)malloc((size_t)PAD_C * cols_C * sizeof(float));

        void *dA = NULL, *dB = NULL, *dC = NULL;
        cudaMalloc(&dA, (size_t)PAD_A * cols_A * sizeof(float));
        cudaMalloc(&dB, (size_t)PAD_B * cols_B * sizeof(float));
        cudaMalloc(&dC, (size_t)PAD_C * cols_C * sizeof(float));
        cudaMemcpy(dA, hA, (size_t)PAD_A * cols_A * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB, (size_t)PAD_B * cols_B * sizeof(float), cudaMemcpyHostToDevice);

        float alpha = 1.25f, beta = 0.5f;
        const int modes[4][2] = {
            {CUBLAS_OP_N, CUBLAS_OP_N},
            {CUBLAS_OP_T, CUBLAS_OP_N},
            {CUBLAS_OP_N, CUBLAS_OP_T},
            {CUBLAS_OP_T, CUBLAS_OP_T}
        };
        for (int t = 0; t < 4; ++t) {
            int ta = modes[t][0], tb = modes[t][1];
            int lda = (ta == CUBLAS_OP_N) ? PAD_A : K + 19;
            int ldb = (tb == CUBLAS_OP_N) ? PAD_B : N + 11;
            int ldc = PAD_C;
            for (size_t idx = 0; idx < (size_t)PAD_C * cols_C; ++idx) hC_init[idx] = SENTINEL;
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < M; ++i)
                    hC_init[(size_t)j * ldc + i] = 0.1f * (float)((i + j) % 7 - 3);

            cudaMemcpy(dC, hC_init, (size_t)PAD_C * cols_C * sizeof(float), cudaMemcpyHostToDevice);
            if (cublasSgemm_v2(cublas, ta, tb, M, N, K, &alpha, (const float *)dA, lda, (const float *)dB, ldb, &beta, (float *)dC, ldc) != 0)
                return 1;
            cudaDeviceSynchronize();
            cudaMemcpy(hC, dC, (size_t)PAD_C * cols_C * sizeof(float), cudaMemcpyDeviceToHost);

            for (int j = 0; j < cols_C; ++j) {
                for (int i = 0; i < ldc; ++i) {
                    if (i >= M || j >= N) {
                        if (hC[(size_t)j * ldc + i] != SENTINEL) sentinel_ok = 0;
                        continue;
                    }
                    double acc = 0.0;
                    for (int p = 0; p < K; ++p) {
                        double av = (ta == CUBLAS_OP_N) ? (double)hA[(size_t)p * lda + i] : (double)hA[(size_t)i * lda + p];
                        double bv = (tb == CUBLAS_OP_N) ? (double)hB[(size_t)j * ldb + p] : (double)hB[(size_t)p * ldb + j];
                        acc += av * bv;
                    }
                    float expected = (float)(alpha * acc + beta * (double)hC_init[(size_t)j * ldc + i]);
                    float d = fabsf(hC[(size_t)j * ldc + i] - expected);
                    if (d > max_gemm_err) max_gemm_err = d;
                }
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        free(hA); free(hB); free(hC_init); free(hC);
        if (!sentinel_ok || max_gemm_err >= 1e-3f) return 1;
    }

    /* 3. 3D single-launch cublasSgemmStridedBatched + strideB=0 broadcast test */
    float batched_err = 0.0f;
    {
        const int B = 8, BM = 64, BN = 64, BK = 64;
        long long stride = (long long)BM * BK;
        size_t total_elems = (size_t)B * (size_t)stride;
        float *hA = alloc_rand(total_elems, 303, 0.5f);
        float *hB = alloc_rand(total_elems, 404, 0.5f);
        float *hC = (float *)calloc(total_elems, sizeof(float));
        void *dA = NULL, *dB = NULL, *dC = NULL;
        cudaMalloc(&dA, total_elems * sizeof(float));
        cudaMalloc(&dB, total_elems * sizeof(float));
        cudaMalloc(&dC, total_elems * sizeof(float));
        cudaMemcpy(dA, hA, total_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB, total_elems * sizeof(float), cudaMemcpyHostToDevice);

        float one = 1.0f, zero = 0.0f;
        if (cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_T, BM, BN, BK, &one,
                (const float *)dA, BM, stride, (const float *)dB, BN, stride,
                &zero, (float *)dC, BM, stride, B) != 0)
            return 1;
        cudaDeviceSynchronize();
        cudaMemcpy(hC, dC, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            const float *Ab = hA + (size_t)b * stride;
            const float *Bb = hB + (size_t)b * stride;
            const float *Cb = hC + (size_t)b * stride;
            for (int j = 0; j < BN; ++j) {
                for (int i = 0; i < BM; ++i) {
                    double acc = 0.0;
                    for (int p = 0; p < BK; ++p)
                        acc += (double)Ab[(size_t)p * BM + i] * (double)Bb[(size_t)p * BN + j];
                    float d = fabsf(Cb[(size_t)j * BM + i] - (float)acc);
                    if (d > batched_err) batched_err = d;
                }
            }
        }

        /* Broadcast check: strideB = 0 with unaligned dims */
        const int bcastB = 4, m2 = 37, n2 = 41, k2 = 29;
        long long stA = (long long)m2 * k2, stC = (long long)m2 * n2;
        if (cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m2, n2, k2, &one,
                (const float *)dA, m2, stA, (const float *)dB, k2, 0LL,
                &zero, (float *)dC, m2, stC, bcastB) != 0)
            return 1;
        cudaDeviceSynchronize();
        cudaMemcpy(hC, dC, (size_t)bcastB * (size_t)stC * sizeof(float), cudaMemcpyDeviceToHost);
        for (int b = 0; b < bcastB; ++b) {
            const float *Ab = hA + (size_t)b * stA;
            const float *Bb = hB;
            const float *Cb = hC + (size_t)b * stC;
            for (int j = 0; j < n2; ++j) {
                for (int i = 0; i < m2; ++i) {
                    double acc = 0.0;
                    for (int p = 0; p < k2; ++p)
                        acc += (double)Ab[(size_t)p * m2 + i] * (double)Bb[(size_t)j * k2 + p];
                    float d = fabsf(Cb[(size_t)j * m2 + i] - (float)acc);
                    if (d > batched_err) batched_err = d;
                }
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        free(hA); free(hB); free(hC);
        if (batched_err >= 1e-3f) return 1;
    }

    /* 4. fused_add_rmsnorm_f32 verification */
    float fused_rms_err = 0.0f;
    {
        const uint32_t R = 64, C = 512;
        float eps = 1e-6f;
        float *hx = alloc_rand(R * C, 505, 0.5f);
        float *hr = alloc_rand(R * C, 606, 0.5f);
        float *hw = alloc_rand(C, 707, 0.5f);
        float *h_norm = (float *)malloc(R * C * sizeof(float));
        float *h_sum = (float *)malloc(R * C * sizeof(float));

        void *dx = NULL, *dr_buf = NULL, *dw = NULL, *don = NULL, *dos = NULL;
        cudaMalloc(&dx, R * C * sizeof(float));
        cudaMalloc(&dr_buf, R * C * sizeof(float));
        cudaMalloc(&dw, C * sizeof(float));
        cudaMalloc(&don, R * C * sizeof(float));
        cudaMalloc(&dos, R * C * sizeof(float));
        cudaMemcpy(dx, hx, R * C * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dr_buf, hr, R * C * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw, C * sizeof(float), cudaMemcpyHostToDevice);

        uint64_t px = (uint64_t)(uintptr_t)dx, pr = (uint64_t)(uintptr_t)dr_buf, pw = (uint64_t)(uintptr_t)dw;
        uint64_t pon = (uint64_t)(uintptr_t)don, pos = (uint64_t)(uintptr_t)dos;
        uint32_t r_arg = R, c_arg = C;
        void *args[8] = { &px, &pr, &pw, &pon, &pos, &r_arg, &c_arg, &eps };
        cuLaunchKernel(fn_fused_rms, 1, 1, 1, R, 1, 1, 0, NULL, args, NULL);
        cudaDeviceSynchronize();
        cudaMemcpy(h_norm, don, R * C * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sum, dos, R * C * sizeof(float), cudaMemcpyDeviceToHost);

        for (uint32_t r = 0; r < R; ++r) {
            double ss = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double s = (double)hx[r * C + c] + (double)hr[r * C + c];
                float d_sum = fabsf(h_sum[r * C + c] - (float)s);
                if (d_sum > fused_rms_err) fused_rms_err = d_sum;
                ss += s * s;
            }
            double inv = 1.0 / sqrt(ss / C + eps);
            for (uint32_t c = 0; c < C; ++c) {
                double s = (double)hx[r * C + c] + (double)hr[r * C + c];
                float exp_n = (float)(s * inv * (double)hw[c]);
                float d_n = fabsf(h_norm[r * C + c] - exp_n);
                if (d_n > fused_rms_err) fused_rms_err = d_n;
            }
        }
        cudaFree(dx); cudaFree(dr_buf); cudaFree(dw); cudaFree(don); cudaFree(dos);
        free(hx); free(hr); free(hw); free(h_norm); free(h_sum);
        if (fused_rms_err >= 1e-4f) return 1;
    }

    /* 5. Cross-stream cudaStreamWaitEvent verification */
    int stream_wait_ok = 1;
    {
        const uint32_t N = 4096;
        float *ha = alloc_rand(N, 808, 1.0f);
        float *hb = alloc_rand(N, 909, 1.0f);
        float *hc = alloc_rand(N, 1010, 1.0f);
        float *hout = (float *)malloc(N * sizeof(float));
        void *da = NULL, *db = NULL, *dc = NULL, *dt = NULL, *dout = NULL;
        cudaMalloc(&da, N * sizeof(float));
        cudaMalloc(&db, N * sizeof(float));
        cudaMalloc(&dc, N * sizeof(float));
        cudaMalloc(&dt, N * sizeof(float));
        cudaMalloc(&dout, N * sizeof(float));
        cudaMemcpy(da, ha, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(db, hb, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dc, hc, N * sizeof(float), cudaMemcpyHostToDevice);

        void *sA = NULL, *sB = NULL, *evA = NULL;
        cudaStreamCreate(&sA);
        cudaStreamCreate(&sB);
        cudaEventCreate(&evA);

        uint64_t pa = (uint64_t)(uintptr_t)da, pb = (uint64_t)(uintptr_t)db, pt = (uint64_t)(uintptr_t)dt;
        uint64_t pc = (uint64_t)(uintptr_t)dc, po = (uint64_t)(uintptr_t)dout;
        uint32_t n_arg = N;
        void *a1[4] = { &pa, &pb, &pt, &n_arg };
        void *a2[4] = { &pt, &pc, &po, &n_arg };

        cuLaunchKernel(fn_add, N / 256, 1, 1, 256, 1, 1, 0, sA, a1, NULL);
        cudaEventRecord(evA, sA);
        cudaStreamWaitEvent(sB, evA, 0);
        cuLaunchKernel(fn_add, N / 256, 1, 1, 256, 1, 1, 0, sB, a2, NULL);
        cudaStreamSynchronize(sB);
        cudaMemcpy(hout, dout, N * sizeof(float), cudaMemcpyDeviceToHost);

        for (uint32_t i = 0; i < N; ++i) {
            if (fabsf(hout[i] - (ha[i] + hb[i] + hc[i])) > 1e-4f) stream_wait_ok = 0;
        }
        cudaEventDestroy(evA);
        cudaStreamDestroy(sA);
        cudaStreamDestroy(sB);
        cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dt); cudaFree(dout);
        free(ha); free(hb); free(hc); free(hout);
        if (!stream_wait_ok) return 1;
    }

    /* 6. Mini Transformer Layer Forward [seq=64, d=512, ff=1024]: Eager Unfused vs Eager Fused vs CUDA Graph Fused */
    const uint32_t SEQ = 64, D = 512, FF = 1024;
    float *x_h   = alloc_rand(SEQ * D, 11, 0.25f);
    float *nw1_h = alloc_rand(D, 12, 0.5f);
    float *wq_h  = alloc_rand(D * D, 13, 0.04f);
    float *wk_h  = alloc_rand(D * D, 14, 0.04f);
    float *wv_h  = alloc_rand(D * D, 15, 0.04f);
    float *wo_h  = alloc_rand(D * D, 16, 0.04f);
    float *nw2_h = alloc_rand(D, 17, 0.5f);
    float *wg_h  = alloc_rand(D * FF, 18, 0.04f);
    float *wu_h  = alloc_rand(D * FF, 19, 0.04f);
    float *wd_h  = alloc_rand(FF * D, 20, 0.04f);
    float *y_eager = (float *)malloc(SEQ * D * sizeof(float));
    float *y_fused = (float *)malloc(SEQ * D * sizeof(float));
    float *y_graph = (float *)malloc(SEQ * D * sizeof(float));

    TransformerCtx tc = {0};
    tc.cublas = cublas;
    tc.cublasSetStream_v2 = cublasSetStream_v2;
    tc.cublasSgemm_v2 = cublasSgemm_v2;
    tc.cuLaunchKernel = cuLaunchKernel;
    tc.fn_rms = fn_rms;
    tc.fn_fused_rms = fn_fused_rms;
    tc.fn_soft = fn_soft;
    tc.fn_silu = fn_silu;
    tc.fn_add = fn_add;
    tc.seq = SEQ; tc.d = D; tc.ff = FF;

    cudaMalloc(&tc.dx, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dnw1, D * sizeof(float));
    cudaMalloc(&tc.dwq, D * D * sizeof(float));
    cudaMalloc(&tc.dwk, D * D * sizeof(float));
    cudaMalloc(&tc.dwv, D * D * sizeof(float));
    cudaMalloc(&tc.dwo, D * D * sizeof(float));
    cudaMalloc(&tc.dnw2, D * sizeof(float));
    cudaMalloc(&tc.dwg, D * FF * sizeof(float));
    cudaMalloc(&tc.dwu, D * FF * sizeof(float));
    cudaMalloc(&tc.dwd, FF * D * sizeof(float));

    cudaMalloc(&tc.dxn, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dq, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dk, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dv, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dscores, SEQ * SEQ * sizeof(float));
    cudaMalloc(&tc.dattn, SEQ * SEQ * sizeof(float));
    cudaMalloc(&tc.dctx, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dout1, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dh, SEQ * D * sizeof(float));
    cudaMalloc(&tc.dfg, SEQ * FF * sizeof(float));
    cudaMalloc(&tc.dfu, SEQ * FF * sizeof(float));
    cudaMalloc(&tc.dff, SEQ * FF * sizeof(float));
    cudaMalloc(&tc.dy, SEQ * D * sizeof(float));

    cudaMemcpy(tc.dx, x_h, SEQ * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dnw1, nw1_h, D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwq, wq_h, D * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwk, wk_h, D * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwv, wv_h, D * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwo, wo_h, D * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dnw2, nw2_h, D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwg, wg_h, D * FF * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwu, wu_h, D * FF * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tc.dwd, wd_h, FF * D * sizeof(float), cudaMemcpyHostToDevice);

    const int TF_WARMUP = 5, TF_ITERS = 30;
    void *ev0 = NULL, *ev1 = NULL;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    /* 6a. Eager Unfused (15 launches/step) */
    for (int i = 0; i < TF_WARMUP; ++i) { run_transformer_layer(&tc, 0, NULL); cudaDeviceSynchronize(); }
    double t0 = now_ms(), gpu_acc = 0.0;
    for (int i = 0; i < TF_ITERS; ++i) {
        cudaEventRecord(ev0, NULL);
        run_transformer_layer(&tc, 0, NULL);
        cudaEventRecord(ev1, NULL);
        cudaDeviceSynchronize();
        float gms = 0.0f; cudaEventElapsedTime(&gms, ev0, ev1);
        gpu_acc += (double)gms;
    }
    double eager_unfused_wall_ms = (now_ms() - t0) / TF_ITERS;
    double eager_unfused_gpu_ms = gpu_acc / TF_ITERS;
    cudaMemcpy(y_eager, tc.dy, SEQ * D * sizeof(float), cudaMemcpyDeviceToHost);

    /* 6b. Eager Fused (14 launches/step using fused_add_rmsnorm_f32) */
    for (int i = 0; i < TF_WARMUP; ++i) { run_transformer_layer(&tc, 1, NULL); cudaDeviceSynchronize(); }
    t0 = now_ms(); gpu_acc = 0.0;
    for (int i = 0; i < TF_ITERS; ++i) {
        cudaEventRecord(ev0, NULL);
        run_transformer_layer(&tc, 1, NULL);
        cudaEventRecord(ev1, NULL);
        cudaDeviceSynchronize();
        float gms = 0.0f; cudaEventElapsedTime(&gms, ev0, ev1);
        gpu_acc += (double)gms;
    }
    double eager_fused_wall_ms = (now_ms() - t0) / TF_ITERS;
    double eager_fused_gpu_ms = gpu_acc / TF_ITERS;
    cudaMemcpy(y_fused, tc.dy, SEQ * D * sizeof(float), cudaMemcpyDeviceToHost);

    /* 6c. CUDA Graph Fused (1 launch/step) + cudaGraphDestroy before replay */
    void *cap_stream = NULL, *tf_graph = NULL, *tf_exec = NULL;
    int cap_status = 0;
    cudaStreamCreate(&cap_stream);
    cudaStreamBeginCapture(cap_stream, 0);
    cudaStreamIsCapturing(cap_stream, &cap_status);
    run_transformer_layer(&tc, 1, cap_stream);
    cudaStreamEndCapture(cap_stream, &tf_graph);
    cublasSetStream_v2(cublas, NULL);
    cudaGraphInstantiate(&tf_exec, tf_graph, NULL, NULL, 0);
    cudaGraphDestroy(tf_graph); /* Explicitly test refcounted GraphCmdList */
    cudaMemset(tc.dy, 0, SEQ * D * sizeof(float));

    for (int i = 0; i < TF_WARMUP; ++i) { cudaGraphLaunch(tf_exec, NULL); cudaDeviceSynchronize(); }
    t0 = now_ms(); gpu_acc = 0.0;
    for (int i = 0; i < TF_ITERS; ++i) {
        cudaEventRecord(ev0, NULL);
        cudaGraphLaunch(tf_exec, NULL);
        cudaEventRecord(ev1, NULL);
        cudaDeviceSynchronize();
        float gms = 0.0f; cudaEventElapsedTime(&gms, ev0, ev1);
        gpu_acc += (double)gms;
    }
    double graph_fused_wall_ms = (now_ms() - t0) / TF_ITERS;
    double graph_fused_gpu_ms = gpu_acc / TF_ITERS;
    cudaMemcpy(y_graph, tc.dy, SEQ * D * sizeof(float), cudaMemcpyDeviceToHost);

    cudaGraphExecDestroy(tf_exec);
    cudaStreamDestroy(cap_stream);

    /* CPU Double Reference */
    float eps = 1e-6f;
    float attn_scale = 1.0f / sqrtf((float)D);
    float *xn_c = malloc(SEQ * D * sizeof(float));
    float *q_c = calloc(SEQ * D, sizeof(float)), *k_c = calloc(SEQ * D, sizeof(float)), *v_c = calloc(SEQ * D, sizeof(float));
    float *sc_c = calloc(SEQ * SEQ, sizeof(float)), *at_c = calloc(SEQ * SEQ, sizeof(float));
    float *ctx_c = calloc(SEQ * D, sizeof(float)), *out1_c = calloc(SEQ * D, sizeof(float)), *h_c = malloc(SEQ * D * sizeof(float));
    float *fg_c = calloc(SEQ * FF, sizeof(float)), *fu_c = calloc(SEQ * FF, sizeof(float)), *ff_c = malloc(SEQ * FF * sizeof(float));
    float *y_ref = malloc(SEQ * D * sizeof(float));

    for (uint32_t r = 0; r < SEQ; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += (double)x_h[r * D + c] * x_h[r * D + c];
        double inv = 1.0 / sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) xn_c[r * D + c] = (float)(x_h[r * D + c] * inv * nw1_h[c]);
    }
    cpu_matmul(xn_c, 0, wq_h, 0, q_c, SEQ, D, D, 1.0f, 0.0f);
    cpu_matmul(xn_c, 0, wk_h, 0, k_c, SEQ, D, D, 1.0f, 0.0f);
    cpu_matmul(xn_c, 0, wv_h, 0, v_c, SEQ, D, D, 1.0f, 0.0f);
    cpu_matmul(q_c, 0, k_c, 1, sc_c, SEQ, SEQ, D, attn_scale, 0.0f);
    for (uint32_t r = 0; r < SEQ; ++r) {
        double mx = sc_c[r * SEQ];
        for (uint32_t c = 1; c < SEQ; ++c) if (sc_c[r * SEQ + c] > mx) mx = sc_c[r * SEQ + c];
        double sm = 0.0;
        for (uint32_t c = 0; c < SEQ; ++c) { double e = exp(sc_c[r * SEQ + c] - mx); at_c[r * SEQ + c] = (float)e; sm += e; }
        for (uint32_t c = 0; c < SEQ; ++c) at_c[r * SEQ + c] = (float)(at_c[r * SEQ + c] / sm);
    }
    cpu_matmul(at_c, 0, v_c, 0, ctx_c, SEQ, D, SEQ, 1.0f, 0.0f);
    cpu_matmul(ctx_c, 0, wo_h, 0, out1_c, SEQ, D, D, 1.0f, 0.0f);
    for (uint32_t i = 0; i < SEQ * D; ++i) h_c[i] = x_h[i] + out1_c[i];

    for (uint32_t r = 0; r < SEQ; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += (double)h_c[r * D + c] * h_c[r * D + c];
        double inv = 1.0 / sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) xn_c[r * D + c] = (float)(h_c[r * D + c] * inv * nw2_h[c]);
    }
    cpu_matmul(xn_c, 0, wg_h, 0, fg_c, SEQ, FF, D, 1.0f, 0.0f);
    cpu_matmul(xn_c, 0, wu_h, 0, fu_c, SEQ, FF, D, 1.0f, 0.0f);
    for (uint32_t i = 0; i < SEQ * FF; ++i) {
        double g = fg_c[i];
        ff_c[i] = (float)((g / (1.0 + exp(-g))) * fu_c[i]);
    }
    cpu_matmul(ff_c, 0, wd_h, 0, out1_c, SEQ, D, FF, 1.0f, 0.0f);
    for (uint32_t i = 0; i < SEQ * D; ++i) y_ref[i] = h_c[i] + out1_c[i];

    float tf_eager_err = max_abs_diff(y_eager, y_ref, SEQ * D);
    float tf_fused_err = max_abs_diff(y_fused, y_ref, SEQ * D);
    float tf_graph_err = max_abs_diff(y_graph, y_ref, SEQ * D);

    /* 7. 50-node micro-dispatch benchmark + back-to-back unsynced 50-launch safety test */
    double micro_eager_us_per_node = 0.0, micro_graph_us_per_node = 0.0;
    double micro_eager_gpu_ms = 0.0, micro_graph_gpu_ms = 0.0;
    float micro_err = 0.0f;
    int back_to_back_50_no_sync_ok = 1;
    {
        const uint32_t MN = 1024, NODES = 50;
        const int ROUNDS = 30;
        float *hm_inc = (float *)malloc(MN * sizeof(float));
        float *hm_out = (float *)malloc(MN * sizeof(float));
        for (uint32_t i = 0; i < MN; ++i) hm_inc[i] = 0.001f;

        void *dm_inc = NULL, *dm_acc = NULL;
        cudaMalloc(&dm_inc, MN * sizeof(float));
        cudaMalloc(&dm_acc, MN * sizeof(float));
        cudaMemcpy(dm_inc, hm_inc, MN * sizeof(float), cudaMemcpyHostToDevice);

        uint64_t pinc = (uint64_t)(uintptr_t)dm_inc, pacc = (uint64_t)(uintptr_t)dm_acc;
        uint32_t mn_arg = MN;
        void *margs[4] = { &pacc, &pinc, &pacc, &mn_arg };

        /* 7a. Back-to-back 50 unsynced launches of a 1-node graph */
        {
            void *bs = NULL, *bg = NULL, *be = NULL;
            cudaStreamCreate(&bs);
            cudaStreamBeginCapture(bs, 0);
            cuLaunchKernel(fn_add, MN / 256, 1, 1, 256, 1, 1, 0, bs, margs, NULL);
            cudaStreamEndCapture(bs, &bg);
            cudaGraphInstantiate(&be, bg, NULL, NULL, 0);
            cudaGraphDestroy(bg);

            cudaMemset(dm_acc, 0, MN * sizeof(float));
            cudaDeviceSynchronize();
            for (int r = 0; r < 50; ++r) {
                cudaGraphLaunch(be, NULL);
            }
            cudaDeviceSynchronize();
            cudaMemcpy(hm_out, dm_acc, MN * sizeof(float), cudaMemcpyDeviceToHost);
            for (uint32_t i = 0; i < MN; ++i) {
                if (fabsf(hm_out[i] - 0.050f) > 1e-4f) back_to_back_50_no_sync_ok = 0;
            }
            cudaGraphExecDestroy(be);
            cudaStreamDestroy(bs);
        }

        /* 7b. Eager 50 nodes per round */
        cudaMemset(dm_acc, 0, MN * sizeof(float));
        cudaDeviceSynchronize();
        t0 = now_ms(); gpu_acc = 0.0;
        for (int r = 0; r < ROUNDS; ++r) {
            cudaEventRecord(ev0, NULL);
            for (uint32_t k = 0; k < NODES; ++k)
                cuLaunchKernel(fn_add, MN / 256, 1, 1, 256, 1, 1, 0, NULL, margs, NULL);
            cudaEventRecord(ev1, NULL);
            cudaDeviceSynchronize();
            float gms = 0.0f; cudaEventElapsedTime(&gms, ev0, ev1);
            gpu_acc += (double)gms;
        }
        double dt_e = (now_ms() - t0) / ROUNDS;
        micro_eager_gpu_ms = gpu_acc / ROUNDS;
        micro_eager_us_per_node = (dt_e * 1000.0) / NODES;

        /* 7c. Graph 50 nodes per round */
        void *ms = NULL, *mg = NULL, *me = NULL;
        cudaStreamCreate(&ms);
        cudaStreamBeginCapture(ms, 0);
        for (uint32_t k = 0; k < NODES; ++k)
            cuLaunchKernel(fn_add, MN / 256, 1, 1, 256, 1, 1, 0, ms, margs, NULL);
        cudaStreamEndCapture(ms, &mg);
        cudaGraphInstantiate(&me, mg, NULL, NULL, 0);
        cudaGraphDestroy(mg);

        cudaGraphLaunch(me, NULL);
        cudaDeviceSynchronize();

        cudaMemset(dm_acc, 0, MN * sizeof(float));
        cudaDeviceSynchronize();
        t0 = now_ms(); gpu_acc = 0.0;
        for (int r = 0; r < ROUNDS; ++r) {
            cudaEventRecord(ev0, NULL);
            cudaGraphLaunch(me, NULL);
            cudaEventRecord(ev1, NULL);
            cudaDeviceSynchronize();
            float gms = 0.0f; cudaEventElapsedTime(&gms, ev0, ev1);
            gpu_acc += (double)gms;
        }
        double dt_g = (now_ms() - t0) / ROUNDS;
        micro_graph_gpu_ms = gpu_acc / ROUNDS;
        micro_graph_us_per_node = (dt_g * 1000.0) / NODES;

        cudaMemcpy(hm_out, dm_acc, MN * sizeof(float), cudaMemcpyDeviceToHost);
        float expected_acc = (float)(ROUNDS * (int)NODES) * 0.001f;
        for (uint32_t i = 0; i < MN; ++i) {
            float d = fabsf(hm_out[i] - expected_acc);
            if (d > micro_err) micro_err = d;
        }
        cudaGraphExecDestroy(me);
        cudaStreamDestroy(ms);
        cudaFree(dm_inc); cudaFree(dm_acc);
        free(hm_inc); free(hm_out);
    }

    int passed = (interior_ok && sentinel_ok && stream_wait_ok && cap_status == 1 && back_to_back_50_no_sync_ok &&
                  max_gemm_err < 1e-3f && batched_err < 1e-3f && fused_rms_err < 1e-4f &&
                  tf_eager_err < 1e-3f && tf_fused_err < 1e-3f && tf_graph_err < 1e-3f &&
                  micro_err < 1e-3f);

    printf("{\n");
    printf("  \"result\": \"%s\",\n", passed ? "pass" : "fail");
    printf("  \"device\": \"%s\",\n", (const char *)prop);
    printf("  \"vram_total_mb\": %.1f,\n", (double)vram_total / (1024.0 * 1024.0));
    printf("  \"interior_ptr_ok\": %s,\n", interior_ok ? "true" : "false");
    printf("  \"strided_sgemm_4modes_max_abs_err\": %.8e,\n", max_gemm_err);
    printf("  \"strided_sentinel_ok\": %s,\n", sentinel_ok ? "true" : "false");
    printf("  \"batched_3d_sgemm_max_abs_err\": %.8e,\n", batched_err);
    printf("  \"fused_add_rmsnorm_max_abs_err\": %.8e,\n", fused_rms_err);
    printf("  \"stream_wait_event_ok\": %s,\n", stream_wait_ok ? "true" : "false");
    printf("  \"stream_capture_status_ok\": %s,\n", (cap_status == 1) ? "true" : "false");
    printf("  \"back_to_back_50_no_sync_ok\": %s,\n", back_to_back_50_no_sync_ok ? "true" : "false");
    printf("  \"transformer_eager_unfused_max_abs_err\": %.8e,\n", tf_eager_err);
    printf("  \"transformer_eager_fused_max_abs_err\": %.8e,\n", tf_fused_err);
    printf("  \"transformer_cuda_graph_max_abs_err\": %.8e,\n", tf_graph_err);
    printf("  \"transformer_eager_unfused_gpu_ms\": %.4f,\n", eager_unfused_gpu_ms);
    printf("  \"transformer_eager_unfused_wall_ms\": %.4f,\n", eager_unfused_wall_ms);
    printf("  \"transformer_eager_fused_gpu_ms\": %.4f,\n", eager_fused_gpu_ms);
    printf("  \"transformer_eager_fused_wall_ms\": %.4f,\n", eager_fused_wall_ms);
    printf("  \"transformer_cuda_graph_gpu_ms\": %.4f,\n", graph_fused_gpu_ms);
    printf("  \"transformer_cuda_graph_wall_ms\": %.4f,\n", graph_fused_wall_ms);
    printf("  \"micro_50nodes_max_abs_err\": %.8e,\n", micro_err);
    printf("  \"micro_50nodes_eager_us_per_node\": %.3f,\n", micro_eager_us_per_node);
    printf("  \"micro_50nodes_graph_us_per_node\": %.3f,\n", micro_graph_us_per_node);
    printf("  \"micro_50nodes_eager_gpu_ms\": %.4f,\n", micro_eager_gpu_ms);
    printf("  \"micro_50nodes_graph_gpu_ms\": %.4f\n", micro_graph_gpu_ms);
    printf("}\n");

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(tc.dx); cudaFree(tc.dnw1); cudaFree(tc.dwq); cudaFree(tc.dwk); cudaFree(tc.dwv); cudaFree(tc.dwo);
    cudaFree(tc.dnw2); cudaFree(tc.dwg); cudaFree(tc.dwu); cudaFree(tc.dwd);
    cudaFree(tc.dxn); cudaFree(tc.dq); cudaFree(tc.dk); cudaFree(tc.dv); cudaFree(tc.dscores); cudaFree(tc.dattn);
    cudaFree(tc.dctx); cudaFree(tc.dout1); cudaFree(tc.dh); cudaFree(tc.dfg); cudaFree(tc.dfu); cudaFree(tc.dff); cudaFree(tc.dy);
    cuModuleUnload(spv);
    cublasDestroy_v2(cublas);
    return passed ? 0 : 1;
}
