// GPU compute kernels compiled by Zig 0.14.1 (-target spirv64-opencl) for Intel Arc B580 (Xe2).
// v0.7 additions over v0.5:
//  - Portable IEEE-754 FP16/BF16 <-> FP32 bit conversion (no SPIR-V fp16 extension needed)
//  - hgemm_{nn,nt,tn,tt}_f16 & bgemm_{nn,nt,tn,tt}_bf16 (+ 3D batched variants)
//  - Single-token Decode GEMV: gemv_f32, gemv_f16, gemv_bf16, gemv_q4_0_f32 (GGML Q4_0 block_q4_0)
//  - Modern LLM operators: rope_f32 (NeoX rotary) & causal_sdpa_f32 (GQA online softmax)

const ElemKind = enum { f32, f16, bf16 };
const GemmLayout = enum { nn, nt, tn, tt };

inline fn globalId0() u32 {
    return @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
}

inline fn globalId1() u32 {
    return @intCast(@workGroupId(1) * @workGroupSize(1) + @workItemId(1));
}

inline fn fp16ToF32(h: u16) f32 {
    const hu: u32 = h;
    const sign: u32 = (hu & 0x8000) << 16;
    const exp: u32 = (hu >> 10) & 0x1F;
    const mant: u32 = hu & 0x03FF;
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        var e: u32 = 113; // 127 - 15 + 1
        var m: u32 = mant;
        while ((m & 0x0400) == 0) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return @bitCast(sign | (e << 23) | (m << 13));
    } else if (exp == 31) {
        return @bitCast(sign | 0x7F800000 | (mant << 13));
    }
    return @bitCast(sign | ((exp + 112) << 23) | (mant << 13));
}

inline fn f32ToFp16(v: f32) u16 {
    const x: u32 = @bitCast(v);
    const sign: u32 = (x >> 16) & 0x8000;
    const raw_exp: u32 = (x >> 23) & 0xFF;
    var mant: u32 = x & 0x007FFFFF;
    if (raw_exp == 0xFF) {
        if (mant != 0) return @truncate(sign | 0x7E00);
        return @truncate(sign | 0x7C00);
    }
    const exp: i32 = @as(i32, @intCast(raw_exp)) - 112;
    if (exp <= 0) {
        if (exp < -10) return @truncate(sign);
        mant = (mant | 0x00800000) >> @intCast(1 - exp);
        const rounded = (mant + 0x00001000 + ((mant >> 13) & 1)) >> 13;
        return @truncate(sign | rounded);
    }
    if (exp >= 31) return @truncate(sign | 0x7C00);
    const r = mant + 0x00001000 + ((mant >> 13) & 1);
    var out_exp: u32 = @intCast(exp);
    var out_mant: u32 = r >> 13;
    if ((out_mant & 0x0400) != 0) {
        out_mant = 0;
        out_exp += 1;
        if (out_exp >= 31) return @truncate(sign | 0x7C00);
    }
    return @truncate(sign | (out_exp << 10) | out_mant);
}

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

inline fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits + 0x7FFF + lsb) >> 16);
}

inline fn PtrConst(comptime K: ElemKind) type {
    return switch (K) {
        .f32 => [*]addrspace(.global) const f32,
        .f16, .bf16 => [*]addrspace(.global) const u16,
    };
}

inline fn PtrMut(comptime K: ElemKind) type {
    return switch (K) {
        .f32 => [*]addrspace(.global) f32,
        .f16, .bf16 => [*]addrspace(.global) u16,
    };
}

inline fn loadElem(comptime K: ElemKind, ptr: PtrConst(K), idx: usize) f32 {
    return switch (K) {
        .f32 => ptr[idx],
        .f16 => fp16ToF32(ptr[idx]),
        .bf16 => bf16ToF32(ptr[idx]),
    };
}

inline fn loadOutElem(comptime K: ElemKind, ptr: PtrMut(K), idx: usize) f32 {
    return switch (K) {
        .f32 => ptr[idx],
        .f16 => fp16ToF32(ptr[idx]),
        .bf16 => bf16ToF32(ptr[idx]),
    };
}

inline fn storeElem(comptime K: ElemKind, ptr: PtrMut(K), idx: usize, val: f32) void {
    switch (K) {
        .f32 => ptr[idx] = val,
        .f16 => ptr[idx] = f32ToFp16(val),
        .bf16 => ptr[idx] = f32ToBf16(val),
    }
}

inline fn gemm_4x4_impl(
    comptime KKind: ElemKind, comptime OutKind: ElemKind,
    comptime Layout: GemmLayout,
    a: PtrConst(KKind),
    b: PtrConst(KKind),
    c: PtrMut(OutKind),
    M: u32,
    N: u32,
    K: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    alpha: f32,
    beta: f32,
) void {
    const col0 = globalId0() * 4;
    const row0 = globalId1() * 4;
    if (row0 >= M or col0 >= N) return;

    if ((Layout == .nn or Layout == .nt) and row0 + 3 < M and col0 + 3 < N) {
        var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
        var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
        var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
        var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

        const a0_base = (@as(usize, row0) + 0) * @as(usize, lda);
        const a1_base = (@as(usize, row0) + 1) * @as(usize, lda);
        const a2_base = (@as(usize, row0) + 2) * @as(usize, lda);
        const a3_base = (@as(usize, row0) + 3) * @as(usize, lda);

        const b0_base = (@as(usize, col0) + 0) * @as(usize, ldb);
        const b1_base = (@as(usize, col0) + 1) * @as(usize, ldb);
        const b2_base = (@as(usize, col0) + 2) * @as(usize, ldb);
        const b3_base = (@as(usize, col0) + 3) * @as(usize, ldb);

        var k: u32 = 0;
        while (k < K) : (k += 1) {
            const ku: usize = k;
            const av0 = loadElem(KKind, a, a0_base + ku);
            const av1 = loadElem(KKind, a, a1_base + ku);
            const av2 = loadElem(KKind, a, a2_base + ku);
            const av3 = loadElem(KKind, a, a3_base + ku);

            var bv0: f32 = undefined;
            var bv1: f32 = undefined;
            var bv2: f32 = undefined;
            var bv3: f32 = undefined;
            if (Layout == .nn) {
                const brow = ku * @as(usize, ldb) + @as(usize, col0);
                bv0 = loadElem(KKind, b, brow + 0);
                bv1 = loadElem(KKind, b, brow + 1);
                bv2 = loadElem(KKind, b, brow + 2);
                bv3 = loadElem(KKind, b, brow + 3);
            } else {
                bv0 = loadElem(KKind, b, b0_base + ku);
                bv1 = loadElem(KKind, b, b1_base + ku);
                bv2 = loadElem(KKind, b, b2_base + ku);
                bv3 = loadElem(KKind, b, b3_base + ku);
            }

            c00 = @mulAdd(f32, av0, bv0, c00); c01 = @mulAdd(f32, av0, bv1, c01);
            c02 = @mulAdd(f32, av0, bv2, c02); c03 = @mulAdd(f32, av0, bv3, c03);
            c10 = @mulAdd(f32, av1, bv0, c10); c11 = @mulAdd(f32, av1, bv1, c11);
            c12 = @mulAdd(f32, av1, bv2, c12); c13 = @mulAdd(f32, av1, bv3, c13);
            c20 = @mulAdd(f32, av2, bv0, c20); c21 = @mulAdd(f32, av2, bv1, c21);
            c22 = @mulAdd(f32, av2, bv2, c22); c23 = @mulAdd(f32, av2, bv3, c23);
            c30 = @mulAdd(f32, av3, bv0, c30); c31 = @mulAdd(f32, av3, bv1, c31);
            c32 = @mulAdd(f32, av3, bv2, c32); c33 = @mulAdd(f32, av3, bv3, c33);
        }

        const c0_off = (@as(usize, row0) + 0) * @as(usize, ldc) + @as(usize, col0);
        const c1_off = (@as(usize, row0) + 1) * @as(usize, ldc) + @as(usize, col0);
        const c2_off = (@as(usize, row0) + 2) * @as(usize, ldc) + @as(usize, col0);
        const c3_off = (@as(usize, row0) + 3) * @as(usize, ldc) + @as(usize, col0);

        if (beta == 0.0) {
            storeElem(OutKind, c, c0_off + 0, alpha * c00); storeElem(OutKind, c, c0_off + 1, alpha * c01);
            storeElem(OutKind, c, c0_off + 2, alpha * c02); storeElem(OutKind, c, c0_off + 3, alpha * c03);
            storeElem(OutKind, c, c1_off + 0, alpha * c10); storeElem(OutKind, c, c1_off + 1, alpha * c11);
            storeElem(OutKind, c, c1_off + 2, alpha * c12); storeElem(OutKind, c, c1_off + 3, alpha * c13);
            storeElem(OutKind, c, c2_off + 0, alpha * c20); storeElem(OutKind, c, c2_off + 1, alpha * c21);
            storeElem(OutKind, c, c2_off + 2, alpha * c22); storeElem(OutKind, c, c2_off + 3, alpha * c23);
            storeElem(OutKind, c, c3_off + 0, alpha * c30); storeElem(OutKind, c, c3_off + 1, alpha * c31);
            storeElem(OutKind, c, c3_off + 2, alpha * c32); storeElem(OutKind, c, c3_off + 3, alpha * c33);
        } else {
            inline for (.{ c0_off, c1_off, c2_off, c3_off }, .{ .{ c00, c01, c02, c03 }, .{ c10, c11, c12, c13 }, .{ c20, c21, c22, c23 }, .{ c30, c31, c32, c33 } }) |coff, row_vals| {
                inline for (0..4) |j_idx| {
                    const prev = loadOutElem(OutKind, c, coff + j_idx);
                    storeElem(OutKind, c, coff + j_idx, @mulAdd(f32, alpha, row_vals[j_idx], beta * prev));
                }
            }
        }
        return;
    }

    if (Layout == .tn or Layout == .tt) {
        var acc: [4][4]f32 = .{.{ 0.0, 0.0, 0.0, 0.0 }} ** 4;
        var k: u32 = 0;
        while (k < K) : (k += 1) {
            const a_row = @as(usize, k) * @as(usize, lda) + @as(usize, row0);
            const b_row = @as(usize, k) * @as(usize, ldb) + @as(usize, col0);
            var av: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            var bv: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            var r: u32 = 0;
            while (r < 4) : (r += 1) {
                if (row0 + r < M) av[r] = loadElem(KKind, a, a_row + @as(usize, r));
                if (col0 + r < N) {
                    const b_idx = if (Layout == .tn)
                        (b_row + @as(usize, r))
                    else
                        ((@as(usize, col0) + @as(usize, r)) * @as(usize, ldb) + @as(usize, k));
                    bv[r] = loadElem(KKind, b, b_idx);
                }
            }
            r = 0;
            while (r < 4) : (r += 1) {
                var j: u32 = 0;
                while (j < 4) : (j += 1) {
                    acc[r][j] = @mulAdd(f32, av[r], bv[j], acc[r][j]);
                }
            }
        }
        var r: u32 = 0;
        while (r < 4) : (r += 1) {
            const rr = row0 + r;
            if (rr >= M) break;
            const crow = @as(usize, rr) * @as(usize, ldc) + @as(usize, col0);
            var j: u32 = 0;
            while (j < 4) : (j += 1) {
                if (col0 + j >= N) break;
                const idx = crow + @as(usize, j);
                const val = if (beta == 0.0) alpha * acc[r][j] else @mulAdd(f32, alpha, acc[r][j], beta * loadOutElem(OutKind, c, idx));
                storeElem(OutKind, c, idx, val);
            }
        }
        return;
    }

    // Tail handler for NN/NT edges
    var r: u32 = 0;
    while (r < 4) : (r += 1) {
        const rr = row0 + r;
        if (rr >= M) break;
        var j: u32 = 0;
        while (j < 4) : (j += 1) {
            const cc = col0 + j;
            if (cc >= N) break;
            var sum: f32 = 0.0;
            var k: u32 = 0;
            while (k < K) : (k += 1) {
                const av = loadElem(KKind, a, @as(usize, rr) * @as(usize, lda) + @as(usize, k));
                const b_idx = if (Layout == .nn)
                    (@as(usize, k) * @as(usize, ldb) + @as(usize, cc))
                else
                    (@as(usize, cc) * @as(usize, ldb) + @as(usize, k));
                const bv = loadElem(KKind, b, b_idx);
                sum = @mulAdd(f32, av, bv, sum);
            }
            const idx = @as(usize, rr) * @as(usize, ldc) + @as(usize, cc);
            const val = if (beta == 0.0) alpha * sum else @mulAdd(f32, alpha, sum, beta * loadOutElem(OutKind, c, idx));
            storeElem(OutKind, c, idx, val);
        }
    }
}

// ==================== FP32 / FP16 / BF16 GEMM + 3D Batched Exports ====================

export fn sgemm_nn_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f32, .f32, .nn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn sgemm_nt_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f32, .f32, .nt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn sgemm_tn_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f32, .f32, .tn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn sgemm_tt_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f32, .f32, .tt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn hgemm_nn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f16, .nn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn hgemm_nt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f16, .nt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn hgemm_tn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f16, .tn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn hgemm_tt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f16, .tt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn bgemm_nn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .bf16, .nn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn bgemm_nt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .bf16, .nt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn bgemm_tn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .bf16, .tn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn bgemm_tt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .bf16, .tt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_hgemm_nn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f32, .nn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_hgemm_nt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f32, .nt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_hgemm_tn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f32, .tn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_hgemm_tt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.f16, .f32, .tt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn mixed_bgemm_nn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .f32, .nn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_bgemm_nt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .f32, .nt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_bgemm_tn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .f32, .tn, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}
export fn mixed_bgemm_tt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemm_4x4_impl(.bf16, .f32, .tt, a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

inline fn batched_dispatch(
    comptime KKind: ElemKind,
    comptime Layout: GemmLayout,
    a: PtrConst(KKind),
    b: PtrConst(KKind),
    c: PtrMut(KKind),
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    sa: u64, sb: u64, sc: u64,
    alpha: f32, beta: f32,
) void {
    const batch: usize = @intCast(@workGroupId(2));
    gemm_4x4_impl(
        KKind, KKind, Layout,
        a + batch * @as(usize, @intCast(sa)),
        b + batch * @as(usize, @intCast(sb)),
        c + batch * @as(usize, @intCast(sc)),
        M, N, K, lda, ldb, ldc, alpha, beta,
    );
}

export fn sgemm_batched_nn_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f32, .nn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn sgemm_batched_nt_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f32, .nt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn sgemm_batched_tn_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f32, .tn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn sgemm_batched_tt_f32(a: PtrConst(.f32), b: PtrConst(.f32), c: PtrMut(.f32), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f32, .tt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}

export fn hgemm_batched_nn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f16, .nn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn hgemm_batched_nt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f16, .nt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn hgemm_batched_tn_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f16, .tn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn hgemm_batched_tt_f16(a: PtrConst(.f16), b: PtrConst(.f16), c: PtrMut(.f16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.f16, .tt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}

export fn bgemm_batched_nn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.bf16, .nn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn bgemm_batched_nt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.bf16, .nt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn bgemm_batched_tn_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.bf16, .tn, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}
export fn bgemm_batched_tt_bf16(a: PtrConst(.bf16), b: PtrConst(.bf16), c: PtrMut(.bf16), M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, sa: u64, sb: u64, sc: u64, alpha: f32, beta: f32) callconv(.kernel) void {
    batched_dispatch(.bf16, .tt, a, b, c, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha, beta);
}

// ==================== LLM Single-Token Decode GEMV ====================

inline fn gemv_impl(
    comptime KKind: ElemKind,
    w: PtrConst(KKind),
    x: PtrConst(KKind),
    y: PtrMut(KKind),
    M: u32,
    K: u32,
    ldw: u32,
    alpha: f32,
    beta: f32,
) void {
    const row = globalId0();
    if (row >= M) return;
    const base = @as(usize, row) * @as(usize, ldw);
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var k: u32 = 0;
    while (k + 3 < K) : (k += 4) {
        const ku: usize = k;
        acc0 = @mulAdd(f32, loadElem(KKind, w, base + ku + 0), loadElem(KKind, x, ku + 0), acc0);
        acc1 = @mulAdd(f32, loadElem(KKind, w, base + ku + 1), loadElem(KKind, x, ku + 1), acc1);
        acc2 = @mulAdd(f32, loadElem(KKind, w, base + ku + 2), loadElem(KKind, x, ku + 2), acc2);
        acc3 = @mulAdd(f32, loadElem(KKind, w, base + ku + 3), loadElem(KKind, x, ku + 3), acc3);
    }
    var sum = (acc0 + acc1) + (acc2 + acc3);
    while (k < K) : (k += 1) {
        const ku: usize = k;
        sum = @mulAdd(f32, loadElem(KKind, w, base + ku), loadElem(KKind, x, ku), sum);
    }
    const ridx: usize = row;
    const out_val = if (beta == 0.0) alpha * sum else @mulAdd(f32, alpha, sum, beta * loadOutElem(KKind, y, ridx));
    storeElem(KKind, y, ridx, out_val);
}

export fn gemv_f32(w: PtrConst(.f32), x: PtrConst(.f32), y: PtrMut(.f32), M: u32, K: u32, ldw: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemv_impl(.f32, w, x, y, M, K, ldw, alpha, beta);
}
export fn gemv_f16(w: PtrConst(.f16), x: PtrConst(.f16), y: PtrMut(.f16), M: u32, K: u32, ldw: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemv_impl(.f16, w, x, y, M, K, ldw, alpha, beta);
}
export fn gemv_bf16(w: PtrConst(.bf16), x: PtrConst(.bf16), y: PtrMut(.bf16), M: u32, K: u32, ldw: u32, alpha: f32, beta: f32) callconv(.kernel) void {
    gemv_impl(.bf16, w, x, y, M, K, ldw, alpha, beta);
}

// GGML block_q4_0 format per 32 weights (18 bytes/block):
// bytes [0..1]: fp16 scale d; bytes [2..17]: 16 packed bytes where qs[j] low nibble is elem j (0..15)
// and high nibble is elem j + 16 (16..31), each nibble minus 8.
export fn gemv_q4_0_f32(
    w_q4: [*]addrspace(.global) const u8,
    x: [*]addrspace(.global) const f32,
    y: [*]addrspace(.global) f32,
    M: u32,
    K: u32,
    alpha: f32,
    beta: f32,
) callconv(.kernel) void {
    const row = globalId0();
    if (row >= M) return;
    const nblk = K / 32;
    const row_byte_base = @as(usize, row) * @as(usize, nblk) * 18;
    var total_sum: f32 = 0.0;
    var b: u32 = 0;
    while (b < nblk) : (b += 1) {
        const blk_off = row_byte_base + @as(usize, b) * 18;
        const d_bits: u16 = @as(u16, w_q4[blk_off]) | (@as(u16, w_q4[blk_off + 1]) << 8);
        const d = fp16ToF32(d_bits);
        const x_off = @as(usize, b) * 32;
        var bsum: f32 = 0.0;
        var j: u32 = 0;
        while (j < 16) : (j += 1) {
            const qbyte = w_q4[blk_off + 2 + @as(usize, j)];
            const q_lo: i32 = @as(i32, qbyte & 0x0F) - 8;
            const q_hi: i32 = @as(i32, qbyte >> 4) - 8;
            bsum = @mulAdd(f32, @as(f32, @floatFromInt(q_lo)), x[x_off + @as(usize, j)], bsum);
            bsum = @mulAdd(f32, @as(f32, @floatFromInt(q_hi)), x[x_off + 16 + @as(usize, j)], bsum);
        }
        total_sum = @mulAdd(f32, d, bsum, total_sum);
    }
    const ridx: usize = row;
    y[ridx] = if (beta == 0.0) alpha * total_sum else @mulAdd(f32, alpha, total_sum, beta * y[ridx]);
}

// ==================== Modern LLM Attention & Positional Kernels ====================

// NeoX-style rotary positional embedding on Q [n_tokens, n_heads_q, head_dim] and K [n_tokens, n_heads_kv, head_dim].
// Dispatched with globalId0() across n_tokens * (head_dim / 2).
export fn rope_f32(
    q: [*]addrspace(.global) f32,
    k: [*]addrspace(.global) f32,
    cos_tbl: [*]addrspace(.global) const f32,
    sin_tbl: [*]addrspace(.global) const f32,
    n_tokens: u32,
    n_heads_q: u32,
    n_heads_kv: u32,
    head_dim: u32,
) callconv(.kernel) void {
    const half_d = head_dim / 2;
    const total = n_tokens * half_d;
    const gid = globalId0();
    if (gid >= total or half_d == 0) return;

    const tok = gid / half_d;
    const p = gid % half_d;
    const tbl_idx = @as(usize, tok) * @as(usize, half_d) + @as(usize, p);
    const c = cos_tbl[tbl_idx];
    const s = sin_tbl[tbl_idx];

    var hq: u32 = 0;
    while (hq < n_heads_q) : (hq += 1) {
        const base = (@as(usize, tok) * @as(usize, n_heads_q) + @as(usize, hq)) * @as(usize, head_dim) + @as(usize, p);
        const x0 = q[base];
        const x1 = q[base + @as(usize, half_d)];
        q[base] = x0 * c - x1 * s;
        q[base + @as(usize, half_d)] = x0 * s + x1 * c;
    }

    var hk: u32 = 0;
    while (hk < n_heads_kv) : (hk += 1) {
        const base = (@as(usize, tok) * @as(usize, n_heads_kv) + @as(usize, hk)) * @as(usize, head_dim) + @as(usize, p);
        const x0 = k[base];
        const x1 = k[base + @as(usize, half_d)];
        k[base] = x0 * c - x1 * s;
        k[base + @as(usize, half_d)] = x0 * s + x1 * c;
    }
}

// GQA causal online-softmax SDPA without O(S^2) temporary score buffer.
// Q: [seq_q, n_heads_q, head_dim], K/V: [seq_kv, n_heads_kv, head_dim], OUT: [seq_q, n_heads_q, head_dim].
export fn causal_sdpa_f32(
    q: [*]addrspace(.global) const f32,
    k: [*]addrspace(.global) const f32,
    v: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    seq_q: u32,
    seq_kv: u32,
    n_heads_q: u32,
    n_heads_kv: u32,
    head_dim: u32,
    scale: f32,
) callconv(.kernel) void {
    const gid = globalId0();
    const total = seq_q * n_heads_q;
    if (gid >= total or head_dim == 0 or seq_kv == 0 or n_heads_kv == 0) return;

    const t = gid / n_heads_q;
    const hq = gid % n_heads_q;
    const gqa_rep = n_heads_q / n_heads_kv;
    const hk = if (gqa_rep > 0) (hq / gqa_rep) else hq;
    const shift = if (seq_kv >= seq_q) (seq_kv - seq_q) else 0;
    const max_kv = @min(seq_kv, t + shift + 1);

    const q_base = (@as(usize, t) * @as(usize, n_heads_q) + @as(usize, hq)) * @as(usize, head_dim);

    // Zero output accumulator slice
    var d: u32 = 0;
    while (d < head_dim) : (d += 1) {
        out[q_base + @as(usize, d)] = 0.0;
    }

    var m_prev: f32 = -3.4028234e38;
    var l_prev: f32 = 0.0;

    var j: u32 = 0;
    while (j < max_kv) : (j += 1) {
        const kv_base = (@as(usize, j) * @as(usize, n_heads_kv) + @as(usize, hk)) * @as(usize, head_dim);
        var dot: f32 = 0.0;
        d = 0;
        while (d < head_dim) : (d += 1) {
            const du: usize = d;
            dot = @mulAdd(f32, q[q_base + du], k[kv_base + du], dot);
        }
        const score = dot * scale;
        const m_new = if (score > m_prev) score else m_prev;
        const alpha_prev = if (j == 0) 0.0 else @exp(m_prev - m_new);
        const w_curr = @exp(score - m_new);
        l_prev = l_prev * alpha_prev + w_curr;
        m_prev = m_new;

        d = 0;
        while (d < head_dim) : (d += 1) {
            const du: usize = d;
            out[q_base + du] = @mulAdd(f32, alpha_prev, out[q_base + du], w_curr * v[kv_base + du]);
        }
    }

    if (l_prev > 0.0) {
        const inv_l = 1.0 / l_prev;
        d = 0;
        while (d < head_dim) : (d += 1) {
            out[q_base + @as(usize, d)] *= inv_l;
        }
    }
}

// ==================== Existing Elementwise / Reduction Kernels ====================

export fn rmsnorm_f32(
    x: [*]addrspace(.global) const f32,
    weight: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
    eps: f32,
) callconv(.kernel) void {
    const row = globalId0();
    if (row >= rows or cols == 0) return;

    const base = @as(usize, row) * @as(usize, cols);
    var sum_sq: f32 = 0.0;
    var c: u32 = 0;
    while (c < cols) : (c += 1) {
        const v = x[base + @as(usize, c)];
        sum_sq = @mulAdd(f32, v, v, sum_sq);
    }
    const mean_sq = sum_sq / @as(f32, @floatFromInt(cols));
    const inv_rms = 1.0 / @sqrt(mean_sq + eps);

    c = 0;
    while (c < cols) : (c += 1) {
        const idx = base + @as(usize, c);
        out[idx] = x[idx] * inv_rms * weight[@as(usize, c)];
    }
}

export fn fused_add_rmsnorm_f32(
    x: [*]addrspace(.global) const f32,
    residual: [*]addrspace(.global) const f32,
    weight: [*]addrspace(.global) const f32,
    out_norm: [*]addrspace(.global) f32,
    out_sum: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
    eps: f32,
) callconv(.kernel) void {
    const row = globalId0();
    if (row >= rows or cols == 0) return;

    const base = @as(usize, row) * @as(usize, cols);
    var sum_sq: f32 = 0.0;
    var c: u32 = 0;
    while (c < cols) : (c += 1) {
        const idx = base + @as(usize, c);
        const s = x[idx] + residual[idx];
        out_sum[idx] = s;
        sum_sq = @mulAdd(f32, s, s, sum_sq);
    }
    const mean_sq = sum_sq / @as(f32, @floatFromInt(cols));
    const inv_rms = 1.0 / @sqrt(mean_sq + eps);

    c = 0;
    while (c < cols) : (c += 1) {
        const idx = base + @as(usize, c);
        out_norm[idx] = out_sum[idx] * inv_rms * weight[@as(usize, c)];
    }
}

export fn softmax_f32(
    x: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
) callconv(.kernel) void {
    const row = globalId0();
    if (row >= rows or cols == 0) return;

    const base = @as(usize, row) * @as(usize, cols);
    var max_v = x[base];
    var c: u32 = 1;
    while (c < cols) : (c += 1) {
        const v = x[base + @as(usize, c)];
        if (v > max_v) max_v = v;
    }

    var sum_exp: f32 = 0.0;
    c = 0;
    while (c < cols) : (c += 1) {
        const idx = base + @as(usize, c);
        const e = @exp(x[idx] - max_v);
        out[idx] = e;
        sum_exp += e;
    }

    const inv_sum = 1.0 / sum_exp;
    c = 0;
    while (c < cols) : (c += 1) {
        const idx = base + @as(usize, c);
        out[idx] = out[idx] * inv_sum;
    }
}

export fn silu_mul_f32(
    gate: [*]addrspace(.global) const f32,
    up: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    n: u32,
) callconv(.kernel) void {
    const i = globalId0();
    if (i >= n) return;
    const idx: usize = i;
    const g = gate[idx];
    const sig = 1.0 / (1.0 + @exp(-g));
    out[idx] = (g * sig) * up[idx];
}

export fn vec_add_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    n: u32,
) callconv(.kernel) void {
    const i = globalId0();
    if (i >= n) return;
    const idx: usize = i;
    out[idx] = a[idx] + b[idx];
}

export fn saxpy_f32(
    x: [*]addrspace(.global) const f32,
    y: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    alpha: f32,
    n: u32,
) callconv(.kernel) void {
    const i = globalId0();
    if (i >= n) return;
    const idx: usize = i;
    out[idx] = @mulAdd(f32, alpha, x[idx], y[idx]);
}

export fn relu_f32(
    x: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    n: u32,
) callconv(.kernel) void {
    const i = globalId0();
    if (i >= n) return;
    const idx: usize = i;
    const v = x[idx];
    out[idx] = if (v > 0.0) v else 0.0;
}

