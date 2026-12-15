// GPU compute kernels compiled by Zig 0.14.1 (-target spirv64-opencl) for Intel Arc B580 (Xe2).
// v0.5 additions over v0.4:
//  - Single-launch 3D batched SGEMM (sgemm_batched_{nn,nt,tn,tt}_f32 via @workGroupId(2))
//  - fused_add_rmsnorm_f32 (eliminates residual vec_add + extra DRAM pass before RMSNorm)
// Keeps clean 1-step 4x4 SSA register-blocked FMA under default 128-GRF for zero IGC spills.

inline fn globalId0() u32 {
    return @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
}

inline fn globalId1() u32 {
    return @intCast(@workGroupId(1) * @workGroupSize(1) + @workItemId(1));
}

inline fn sgemm_nn_impl(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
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

    if (row0 + 3 < M and col0 + 3 < N) {
        var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
        var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
        var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
        var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

        const b0_base = (@as(usize, row0) + 0) * @as(usize, lda);
        const b1_base = (@as(usize, row0) + 1) * @as(usize, lda);
        const b2_base = (@as(usize, row0) + 2) * @as(usize, lda);
        const b3_base = (@as(usize, row0) + 3) * @as(usize, lda);

        var k: u32 = 0;
        while (k < K) : (k += 1) {
            const ku: usize = k;
            const a0 = a[b0_base + ku]; const a1 = a[b1_base + ku];
            const a2 = a[b2_base + ku]; const a3 = a[b3_base + ku];
            const brow = ku * @as(usize, ldb) + @as(usize, col0);
            const bv0 = b[brow + 0]; const bv1 = b[brow + 1];
            const bv2 = b[brow + 2]; const bv3 = b[brow + 3];

            c00 = @mulAdd(f32, a0, bv0, c00); c01 = @mulAdd(f32, a0, bv1, c01);
            c02 = @mulAdd(f32, a0, bv2, c02); c03 = @mulAdd(f32, a0, bv3, c03);
            c10 = @mulAdd(f32, a1, bv0, c10); c11 = @mulAdd(f32, a1, bv1, c11);
            c12 = @mulAdd(f32, a1, bv2, c12); c13 = @mulAdd(f32, a1, bv3, c13);
            c20 = @mulAdd(f32, a2, bv0, c20); c21 = @mulAdd(f32, a2, bv1, c21);
            c22 = @mulAdd(f32, a2, bv2, c22); c23 = @mulAdd(f32, a2, bv3, c23);
            c30 = @mulAdd(f32, a3, bv0, c30); c31 = @mulAdd(f32, a3, bv1, c31);
            c32 = @mulAdd(f32, a3, bv2, c32); c33 = @mulAdd(f32, a3, bv3, c33);
        }

        const c0_off = (@as(usize, row0) + 0) * @as(usize, ldc) + @as(usize, col0);
        const c1_off = (@as(usize, row0) + 1) * @as(usize, ldc) + @as(usize, col0);
        const c2_off = (@as(usize, row0) + 2) * @as(usize, ldc) + @as(usize, col0);
        const c3_off = (@as(usize, row0) + 3) * @as(usize, ldc) + @as(usize, col0);

        if (beta == 0.0) {
            c[c0_off + 0] = alpha * c00; c[c0_off + 1] = alpha * c01; c[c0_off + 2] = alpha * c02; c[c0_off + 3] = alpha * c03;
            c[c1_off + 0] = alpha * c10; c[c1_off + 1] = alpha * c11; c[c1_off + 2] = alpha * c12; c[c1_off + 3] = alpha * c13;
            c[c2_off + 0] = alpha * c20; c[c2_off + 1] = alpha * c21; c[c2_off + 2] = alpha * c22; c[c2_off + 3] = alpha * c23;
            c[c3_off + 0] = alpha * c30; c[c3_off + 1] = alpha * c31; c[c3_off + 2] = alpha * c32; c[c3_off + 3] = alpha * c33;
        } else {
            c[c0_off + 0] = @mulAdd(f32, alpha, c00, beta * c[c0_off + 0]); c[c0_off + 1] = @mulAdd(f32, alpha, c01, beta * c[c0_off + 1]);
            c[c0_off + 2] = @mulAdd(f32, alpha, c02, beta * c[c0_off + 2]); c[c0_off + 3] = @mulAdd(f32, alpha, c03, beta * c[c0_off + 3]);
            c[c1_off + 0] = @mulAdd(f32, alpha, c10, beta * c[c1_off + 0]); c[c1_off + 1] = @mulAdd(f32, alpha, c11, beta * c[c1_off + 1]);
            c[c1_off + 2] = @mulAdd(f32, alpha, c12, beta * c[c1_off + 2]); c[c1_off + 3] = @mulAdd(f32, alpha, c13, beta * c[c1_off + 3]);
            c[c2_off + 0] = @mulAdd(f32, alpha, c20, beta * c[c2_off + 0]); c[c2_off + 1] = @mulAdd(f32, alpha, c21, beta * c[c2_off + 1]);
            c[c2_off + 2] = @mulAdd(f32, alpha, c22, beta * c[c2_off + 2]); c[c2_off + 3] = @mulAdd(f32, alpha, c23, beta * c[c2_off + 3]);
            c[c3_off + 0] = @mulAdd(f32, alpha, c30, beta * c[c3_off + 0]); c[c3_off + 1] = @mulAdd(f32, alpha, c31, beta * c[c3_off + 1]);
            c[c3_off + 2] = @mulAdd(f32, alpha, c32, beta * c[c3_off + 2]); c[c3_off + 3] = @mulAdd(f32, alpha, c33, beta * c[c3_off + 3]);
        }
    } else {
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
                    sum = @mulAdd(
                        f32,
                        a[@as(usize, rr) * @as(usize, lda) + @as(usize, k)],
                        b[@as(usize, k) * @as(usize, ldb) + @as(usize, cc)],
                        sum,
                    );
                }
                const idx = @as(usize, rr) * @as(usize, ldc) + @as(usize, cc);
                c[idx] = if (beta == 0.0) alpha * sum else @mulAdd(f32, alpha, sum, beta * c[idx]);
            }
        }
    }
}

inline fn sgemm_nt_impl(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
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

    if (row0 + 3 < M and col0 + 3 < N) {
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
            const av0 = a[a0_base + ku]; const av1 = a[a1_base + ku];
            const av2 = a[a2_base + ku]; const av3 = a[a3_base + ku];
            const bv0 = b[b0_base + ku]; const bv1 = b[b1_base + ku];
            const bv2 = b[b2_base + ku]; const bv3 = b[b3_base + ku];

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
            c[c0_off + 0] = alpha * c00; c[c0_off + 1] = alpha * c01; c[c0_off + 2] = alpha * c02; c[c0_off + 3] = alpha * c03;
            c[c1_off + 0] = alpha * c10; c[c1_off + 1] = alpha * c11; c[c1_off + 2] = alpha * c12; c[c1_off + 3] = alpha * c13;
            c[c2_off + 0] = alpha * c20; c[c2_off + 1] = alpha * c21; c[c2_off + 2] = alpha * c22; c[c2_off + 3] = alpha * c23;
            c[c3_off + 0] = alpha * c30; c[c3_off + 1] = alpha * c31; c[c3_off + 2] = alpha * c32; c[c3_off + 3] = alpha * c33;
        } else {
            c[c0_off + 0] = @mulAdd(f32, alpha, c00, beta * c[c0_off + 0]); c[c0_off + 1] = @mulAdd(f32, alpha, c01, beta * c[c0_off + 1]);
            c[c0_off + 2] = @mulAdd(f32, alpha, c02, beta * c[c0_off + 2]); c[c0_off + 3] = @mulAdd(f32, alpha, c03, beta * c[c0_off + 3]);
            c[c1_off + 0] = @mulAdd(f32, alpha, c10, beta * c[c1_off + 0]); c[c1_off + 1] = @mulAdd(f32, alpha, c11, beta * c[c1_off + 1]);
            c[c1_off + 2] = @mulAdd(f32, alpha, c12, beta * c[c1_off + 2]); c[c1_off + 3] = @mulAdd(f32, alpha, c13, beta * c[c1_off + 3]);
            c[c2_off + 0] = @mulAdd(f32, alpha, c20, beta * c[c2_off + 0]); c[c2_off + 1] = @mulAdd(f32, alpha, c21, beta * c[c2_off + 1]);
            c[c2_off + 2] = @mulAdd(f32, alpha, c22, beta * c[c2_off + 2]); c[c2_off + 3] = @mulAdd(f32, alpha, c23, beta * c[c2_off + 3]);
            c[c3_off + 0] = @mulAdd(f32, alpha, c30, beta * c[c3_off + 0]); c[c3_off + 1] = @mulAdd(f32, alpha, c31, beta * c[c3_off + 1]);
            c[c3_off + 2] = @mulAdd(f32, alpha, c32, beta * c[c3_off + 2]); c[c3_off + 3] = @mulAdd(f32, alpha, c33, beta * c[c3_off + 3]);
        }
    } else {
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
                    sum = @mulAdd(
                        f32,
                        a[@as(usize, rr) * @as(usize, lda) + @as(usize, k)],
                        b[@as(usize, cc) * @as(usize, ldb) + @as(usize, k)],
                        sum,
                    );
                }
                const idx = @as(usize, rr) * @as(usize, ldc) + @as(usize, cc);
                c[idx] = if (beta == 0.0) alpha * sum else @mulAdd(f32, alpha, sum, beta * c[idx]);
            }
        }
    }
}

inline fn sgemm_tn_impl(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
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

    var acc: [4][4]f32 = .{.{ 0.0, 0.0, 0.0, 0.0 }} ** 4;
    var k: u32 = 0;
    while (k < K) : (k += 1) {
        const a_row = @as(usize, k) * @as(usize, lda) + @as(usize, row0);
        const b_row = @as(usize, k) * @as(usize, ldb) + @as(usize, col0);
        var av: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var bv: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var r: u32 = 0;
        while (r < 4) : (r += 1) {
            if (row0 + r < M) av[r] = a[a_row + @as(usize, r)];
            if (col0 + r < N) bv[r] = b[b_row + @as(usize, r)];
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
            c[idx] = if (beta == 0.0) alpha * acc[r][j] else @mulAdd(f32, alpha, acc[r][j], beta * c[idx]);
        }
    }
}

inline fn sgemm_tt_impl(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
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

    var acc: [4][4]f32 = .{.{ 0.0, 0.0, 0.0, 0.0 }} ** 4;
    var k: u32 = 0;
    while (k < K) : (k += 1) {
        const a_row = @as(usize, k) * @as(usize, lda) + @as(usize, row0);
        var av: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var bv: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var r: u32 = 0;
        while (r < 4) : (r += 1) {
            if (row0 + r < M) av[r] = a[a_row + @as(usize, r)];
            if (col0 + r < N) bv[r] = b[(@as(usize, col0) + @as(usize, r)) * @as(usize, ldb) + @as(usize, k)];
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
            c[idx] = if (beta == 0.0) alpha * acc[r][j] else @mulAdd(f32, alpha, acc[r][j], beta * c[idx]);
        }
    }
}

export fn sgemm_nn_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    sgemm_nn_impl(a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_nt_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    sgemm_nt_impl(a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_tn_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    sgemm_tn_impl(a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_tt_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    sgemm_tt_impl(a, b, c, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_batched_nn_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    stride_a: u64, stride_b: u64, stride_c: u64,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    const batch: usize = @intCast(@workGroupId(2));
    const a_b = a + batch * @as(usize, @intCast(stride_a));
    const b_b = b + batch * @as(usize, @intCast(stride_b));
    const c_b = c + batch * @as(usize, @intCast(stride_c));
    sgemm_nn_impl(a_b, b_b, c_b, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_batched_nt_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    stride_a: u64, stride_b: u64, stride_c: u64,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    const batch: usize = @intCast(@workGroupId(2));
    const a_b = a + batch * @as(usize, @intCast(stride_a));
    const b_b = b + batch * @as(usize, @intCast(stride_b));
    const c_b = c + batch * @as(usize, @intCast(stride_c));
    sgemm_nt_impl(a_b, b_b, c_b, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_batched_tn_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    stride_a: u64, stride_b: u64, stride_c: u64,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    const batch: usize = @intCast(@workGroupId(2));
    const a_b = a + batch * @as(usize, @intCast(stride_a));
    const b_b = b + batch * @as(usize, @intCast(stride_b));
    const c_b = c + batch * @as(usize, @intCast(stride_c));
    sgemm_tn_impl(a_b, b_b, c_b, M, N, K, lda, ldb, ldc, alpha, beta);
}

export fn sgemm_batched_tt_f32(
    a: [*]addrspace(.global) const f32,
    b: [*]addrspace(.global) const f32,
    c: [*]addrspace(.global) f32,
    M: u32, N: u32, K: u32,
    lda: u32, ldb: u32, ldc: u32,
    stride_a: u64, stride_b: u64, stride_c: u64,
    alpha: f32, beta: f32,
) callconv(.kernel) void {
    const batch: usize = @intCast(@workGroupId(2));
    const a_b = a + batch * @as(usize, @intCast(stride_a));
    const b_b = b + batch * @as(usize, @intCast(stride_b));
    const c_b = c + batch * @as(usize, @intCast(stride_c));
    sgemm_tt_impl(a_b, b_b, c_b, M, N, K, lda, ldb, ldc, alpha, beta);
}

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
