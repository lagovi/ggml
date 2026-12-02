#pragma once

// Computes C[M x N] += A[M x K] * B[K x N]

#include "simd-mappings.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline void ggml_simd_gemm_4x4_asm_k4(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int K, int N, int k4) {
    const float * a0 = A;
    const float * a1 = A + K;
    const float * a2 = A + 2 * K;
    const float * a3 = A + 3 * K;
    const float * bp = B;
    const int64_t nbytes = (int64_t)N * 4;
    float * c0 = C;
    float * c1 = C + N;
    float * c2 = C + 2 * N;
    float * c3 = C + 3 * N;
    uint64_t kk = (uint64_t)k4;
    __asm__ volatile(
        "ldp q0, q1, [%[c0]]\n\t" "ldp q2, q3, [%[c0], #32]\n\t"
        "ldp q4, q5, [%[c1]]\n\t" "ldp q6, q7, [%[c1], #32]\n\t"
        "ldp q8, q9, [%[c2]]\n\t" "ldp q10, q11, [%[c2], #32]\n\t"
        "ldp q12, q13, [%[c3]]\n\t" "ldp q14, q15, [%[c3], #32]\n\t"
        "1:\n\t"
        "ldr q16, [%[a0]], #16\n\t"
        "ldr q17, [%[a1]], #16\n\t"
        "ldr q18, [%[a2]], #16\n\t"
        "ldr q19, [%[a3]], #16\n\t"
        "ldp q20, q21, [%[bp]]\n\t"
        "ldp q22, q23, [%[bp], #32]\n\t"
        "add %[bp], %[bp], %[nb]\n\t"
        "ldp q24, q25, [%[bp]]\n\t"
        "ldp q26, q27, [%[bp], #32]\n\t"
        "add %[bp], %[bp], %[nb]\n\t"
        "fmla v0.4s, v20.4s, v16.s[0]\n\t" "fmla v1.4s, v21.4s, v16.s[0]\n\t"
        "fmla v2.4s, v22.4s, v16.s[0]\n\t" "fmla v3.4s, v23.4s, v16.s[0]\n\t"
        "fmla v4.4s, v20.4s, v17.s[0]\n\t" "fmla v5.4s, v21.4s, v17.s[0]\n\t"
        "fmla v6.4s, v22.4s, v17.s[0]\n\t" "fmla v7.4s, v23.4s, v17.s[0]\n\t"
        "fmla v8.4s, v20.4s, v18.s[0]\n\t" "fmla v9.4s, v21.4s, v18.s[0]\n\t"
        "fmla v10.4s, v22.4s, v18.s[0]\n\t" "fmla v11.4s, v23.4s, v18.s[0]\n\t"
        "fmla v12.4s, v20.4s, v19.s[0]\n\t" "fmla v13.4s, v21.4s, v19.s[0]\n\t"
        "fmla v14.4s, v22.4s, v19.s[0]\n\t" "fmla v15.4s, v23.4s, v19.s[0]\n\t"
        "ldp q20, q21, [%[bp]]\n\t"
        "ldp q22, q23, [%[bp], #32]\n\t"
        "add %[bp], %[bp], %[nb]\n\t"
        "fmla v0.4s, v24.4s, v16.s[1]\n\t" "fmla v1.4s, v25.4s, v16.s[1]\n\t"
        "fmla v2.4s, v26.4s, v16.s[1]\n\t" "fmla v3.4s, v27.4s, v16.s[1]\n\t"
        "fmla v4.4s, v24.4s, v17.s[1]\n\t" "fmla v5.4s, v25.4s, v17.s[1]\n\t"
        "fmla v6.4s, v26.4s, v17.s[1]\n\t" "fmla v7.4s, v27.4s, v17.s[1]\n\t"
        "fmla v8.4s, v24.4s, v18.s[1]\n\t" "fmla v9.4s, v25.4s, v18.s[1]\n\t"
        "fmla v10.4s, v26.4s, v18.s[1]\n\t" "fmla v11.4s, v27.4s, v18.s[1]\n\t"
        "fmla v12.4s, v24.4s, v19.s[1]\n\t" "fmla v13.4s, v25.4s, v19.s[1]\n\t"
        "fmla v14.4s, v26.4s, v19.s[1]\n\t" "fmla v15.4s, v27.4s, v19.s[1]\n\t"
        "ldp q24, q25, [%[bp]]\n\t"
        "ldp q26, q27, [%[bp], #32]\n\t"
        "add %[bp], %[bp], %[nb]\n\t"
        "fmla v0.4s, v20.4s, v16.s[2]\n\t" "fmla v1.4s, v21.4s, v16.s[2]\n\t"
        "fmla v2.4s, v22.4s, v16.s[2]\n\t" "fmla v3.4s, v23.4s, v16.s[2]\n\t"
        "fmla v4.4s, v20.4s, v17.s[2]\n\t" "fmla v5.4s, v21.4s, v17.s[2]\n\t"
        "fmla v6.4s, v22.4s, v17.s[2]\n\t" "fmla v7.4s, v23.4s, v17.s[2]\n\t"
        "fmla v8.4s, v20.4s, v18.s[2]\n\t" "fmla v9.4s, v21.4s, v18.s[2]\n\t"
        "fmla v10.4s, v22.4s, v18.s[2]\n\t" "fmla v11.4s, v23.4s, v18.s[2]\n\t"
        "fmla v12.4s, v20.4s, v19.s[2]\n\t" "fmla v13.4s, v21.4s, v19.s[2]\n\t"
        "fmla v14.4s, v22.4s, v19.s[2]\n\t" "fmla v15.4s, v23.4s, v19.s[2]\n\t"
        "fmla v0.4s, v24.4s, v16.s[3]\n\t" "fmla v1.4s, v25.4s, v16.s[3]\n\t"
        "fmla v2.4s, v26.4s, v16.s[3]\n\t" "fmla v3.4s, v27.4s, v16.s[3]\n\t"
        "fmla v4.4s, v24.4s, v17.s[3]\n\t" "fmla v5.4s, v25.4s, v17.s[3]\n\t"
        "fmla v6.4s, v26.4s, v17.s[3]\n\t" "fmla v7.4s, v27.4s, v17.s[3]\n\t"
        "fmla v8.4s, v24.4s, v18.s[3]\n\t" "fmla v9.4s, v25.4s, v18.s[3]\n\t"
        "fmla v10.4s, v26.4s, v18.s[3]\n\t" "fmla v11.4s, v27.4s, v18.s[3]\n\t"
        "fmla v12.4s, v24.4s, v19.s[3]\n\t" "fmla v13.4s, v25.4s, v19.s[3]\n\t"
        "fmla v14.4s, v26.4s, v19.s[3]\n\t" "fmla v15.4s, v27.4s, v19.s[3]\n\t"
        "subs %[kk], %[kk], #1\n\t"
        "b.ne 1b\n\t"
        "stp q0, q1, [%[c0]]\n\t" "stp q2, q3, [%[c0], #32]\n\t"
        "stp q4, q5, [%[c1]]\n\t" "stp q6, q7, [%[c1], #32]\n\t"
        "stp q8, q9, [%[c2]]\n\t" "stp q10, q11, [%[c2], #32]\n\t"
        "stp q12, q13, [%[c3]]\n\t" "stp q14, q15, [%[c3], #32]\n\t"
        : [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3),
          [bp] "+r"(bp), [kk] "+r"(kk)
        : [c0] "r"(c0), [c1] "r"(c1), [c2] "r"(c2), [c3] "r"(c3), [nb] "r"(nbytes)
        : "cc", "memory",
          "v0","v1","v2","v3","v4","v5","v6","v7",
          "v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27"
    );
}
#endif

// TODO: add support for sizeless vector types
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)

// TODO: untested on avx512
// These are in units of GGML_F32_EPR
#if defined(__AVX512F__) || defined (__ARM_NEON__) || defined(__ARM_NEON)
    static constexpr int GEMM_RM = 4;
    static constexpr int GEMM_RN = 4; // 16+4+1 = 25/32
#elif defined(__AVX2__) || defined(__AVX__)
    static constexpr int GEMM_RM = 6;
    static constexpr int GEMM_RN = 2; // 12+2+1 = 15/16
#else
    static constexpr int GEMM_RM = 2;
    static constexpr int GEMM_RN = 2;
#endif

template <int RM, int RN>
static inline void simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

#if defined(__aarch64__) && defined(__ARM_NEON)
    if (RM == 4 && RN == 4 && K >= 4) {
        const int k4 = K >> 2;
        ggml_simd_gemm_4x4_asm_k4(C, A, B, K, N, k4);
        int64_t k_rem = (int64_t)k4 << 2;
        if (k_rem < K) {
            float32x4_t acc[4][4];
            for (int64_t i = 0; i < 4; i++) {
                for (int r = 0; r < 4; r++) {
                    acc[i][r] = vld1q_f32(C + i * N + r * 4);
                }
            }
            for (int64_t kk = k_rem; kk < K; kk++) {
                float32x4_t Bv[4];
                for (int r = 0; r < 4; r++) {
                    Bv[r] = vld1q_f32(B + kk * N + r * 4);
                }
                for (int64_t i = 0; i < 4; i++) {
                    float32x4_t p = vdupq_n_f32(A[i * K + kk]);
                    for (int r = 0; r < 4; r++) {
                        acc[i][r] = vfmaq_f32(acc[i][r], Bv[r], p);
                    }
                }
            }
            for (int64_t i = 0; i < 4; i++) {
                for (int r = 0; r < 4; r++) {
                    vst1q_f32(C + i * N + r * 4, acc[i][r]);
                }
            }
        }
        return;
    }
#endif

    GGML_F32_VEC acc[RM][RN];
    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GGML_F32_VEC_LOAD(C + i * N + r * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        GGML_F32_VEC Bv[RN];
        for (int r = 0; r < RN; r++) {
            Bv[r] = GGML_F32_VEC_LOAD(B + kk * N + r * KN);
        }
        for (int64_t i = 0; i < RM; i++) {
            GGML_F32_VEC p = GGML_F32_VEC_SET1(A[i * K + kk]);
            for (int r = 0; r < RN; r++) {
                acc[i][r] = GGML_F32_VEC_FMA(acc[i][r], Bv[r], p);
            }
        }
    }

    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            GGML_F32_VEC_STORE(C + i * N + r * KN, acc[i][r]);
        }
    }
}

template <int RM>
static inline void simd_gemm_ukernel_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int cols)
{
#if defined(__AVX512F__)
    const __mmask16 mask = (1u << cols) - 1;
    __m512 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm512_maskz_loadu_ps(mask, C + i * N);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m512 b = _mm512_maskz_loadu_ps(mask, B + kk * N);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(A[i * K + kk]), b, acc[i], mask);
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm512_mask_storeu_ps(C + i * N, mask, acc[i]);
    }
#elif defined(__AVX2__)
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm256_maskload_ps(C + i * N, mask);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m256 b = _mm256_maskload_ps(B + kk * N, mask);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = GGML_F32_VEC_FMA(acc[i], b, _mm256_set1_ps(A[i * K + kk]));
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm256_maskstore_ps(C + i * N, mask, acc[i]);
    }
#else
    for (int64_t j = 0; j < cols; j++) {
        for (int64_t i = 0; i < RM; i++) {
            float a = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                a += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = a;
        }
    }
#endif
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<GEMM_RM, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<GEMM_RM, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    // Tail rows: one at a time
    for (; ii < M; ii++) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<1, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<1, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<1>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += K;
        C += N;
    }
}
#elif defined(GGML_SIMD) && defined(__riscv_v_intrinsic)
// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7
// Microkernel: C[RM x vl] += A[RM x K] * B[K x N]
template <int RM>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = __riscv_vle32_v_f32m4(C + 6 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vfloat32m4_t b_0 = __riscv_vle32_v_f32m4(B + kk * N, vl);

                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * K + kk], b_0, vl);
    }

                          __riscv_vse32_v_f32m4(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) __riscv_vse32_v_f32m4(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) __riscv_vse32_v_f32m4(C + 2 * N, acc_2, vl);
    if constexpr (RM > 3) __riscv_vse32_v_f32m4(C + 3 * N, acc_3, vl);
    if constexpr (RM > 4) __riscv_vse32_v_f32m4(C + 4 * N, acc_4, vl);
    if constexpr (RM > 5) __riscv_vse32_v_f32m4(C + 5 * N, acc_5, vl);
    if constexpr (RM > 6) __riscv_vse32_v_f32m4(C + 6 * N, acc_6, vl);
}

template <int RM>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}

static constexpr int GEMM_RM = 7;

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1>(C, A, B, K, N, KN, remaining_rows);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#else // scalar path

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

#endif // GGML_SIMD
