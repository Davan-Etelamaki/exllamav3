#pragma once

// Fast dense trellis-quantization specialization for K = 2..4 on the 16x16 tile path
// (LT = 256), implemented against this repository's kernel layout
// (quantize_tiles_kernel.cuh / quantize_tiles_optimized.cuh) from the concepts
// published in exl3-fast-quant (github.com/MiaAI-Lab/exl3-fast-quant).
// No code was transplanted; the literal reconstruction math is copied verbatim with citation:
//
//   prev_edge = (k << (16 - 2 * K)) | (edge >> K)      // exl3-fast-quant quantize_tiles_kernel.cuh
//   encoded   = (k << (16 - K)) | edge                  // exl3-fast-quant quantize_tiles_kernel.cuh
//
// which is algebraically the existing optimized kernel's traceback identity
// (quantize_tiles_optimized.cuh).
//
// Concepts adopted: (1) tighter bit-packed history — 2 bits/edge for K = 2, 4 bits/edge
// for K = 3/4 (the optimized kernel keeps 8 bits/edge for K >= 2), which cuts temp_edges
// store traffic 4x (K = 2) / 2x (K = 3, 4) and lets the launcher keep larger resident waves;
// (2) branchless half2 minima with strict-< tie order preserved (the first k wins, matching
// the existing kernel's c == 0 initialize-then-strict-less semantics); (3) 8-wide (4 x half2)
// per thread for K = 2/3 with vectorized 128-bit cost stores and 4-wide for K = 4 (the
// reference keeps K = 4 at 4-wide to avoid register spills); (4) parallel backward() decode:
// thread 0 traces the pointer chain into shared memory, then threads 0..L-1 decode and write
// their positions in parallel. The dead pass-1 write skip (ri < L / 2) matches the existing
// kernel and is kept.
//
// Selected only when EXL3_FAST_QUANT=1 (default off) and the dense specializations are chosen
// for the architecture; every other configuration runs the existing kernels unchanged.

#include <type_traits>
#include "quantize_tiles_optimized.cuh"

// Identity marker for build read-back: strings exllamav3_ext*.so | grep EXL3_FAST_QUANT_ID
#define EXL3_FAST_QUANT_ID "exl3-fast-quant-port/K2-4"

namespace qt_fast
{
    // Branchless per-half minimum with packed candidate keys. m is the per-half strict-less mask;
    // the select keeps the incumbent on ties (strict <), matching the existing kernel's update order.
    __device__ __forceinline__ void keep_min(half2 err2, uint32_t k_pack, half2& best2, uint32_t& best_k)
    {
        const unsigned m = __hlt2_mask(err2, best2);
        const unsigned e = (unsigned) *reinterpret_cast<const uint32_t*>(&err2);
        const unsigned b = (unsigned) *reinterpret_cast<const uint32_t*>(&best2);
        const unsigned sel = (e & m) | (b & ~m);
        best2 = *reinterpret_cast<const half2*>(&sel);
        best_k = (k_pack & m) | (best_k & ~m);
    }

    // Bytes of packed history per tile row (one row = one trellis step's edges for one position)
    template <int K>
    constexpr int row_bytes(int edges)
    {
        return K == 2 ? edges / 4 : edges / 2;
    }
}

template <int K, int cb>
__global__ __launch_bounds__(qt_optimized_threads(K, cb), K >= 3 ? 2 : 1)
void quantize_tiles_fast_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr,
    const half2* __restrict__ lut,
    const int tile_len
)
{
    static_assert(K >= 2 && K <= 4, "quantize_tiles_fast_kernel covers K = 2..4 (LT = 256 tiles only)");
    static_assert(cb >= 0 && cb <= 2);
    constexpr int L = 256;
    constexpr int NT = qt_optimized_threads(K, cb);
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr int G = 8 / (K == 4 ? 2 : 1);   // outs per thread-step: 8-wide for K = 2/3, 4-wide for K = 4
    constexpr int edges_bytes = qt_fast::row_bytes<K>(edges);

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (int64_t) L * tile_idx;
    float* output_tile = output_tiles_ptr + (int64_t) L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (int64_t) L * tile_idx;
    uint8_t* temp_edges = reinterpret_cast<uint8_t*>(temp_edges_ptr) + (int64_t) L * edges_bytes * tile_idx;

    extern __shared__ uint8_t shbuf[];
    half* sh_input_tile = reinterpret_cast<half*>(shbuf);
    int* sh_idx = reinterpret_cast<int*>(shbuf + L * sizeof(half) + 64);
    uint16_t* sh_encoded = reinterpret_cast<uint16_t*>(shbuf);   // aliases sh_input_tile, final backward only
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    half* temp_costs_inc = temp_costs + edges;

    for (int i = thread; i < L; i += NT) sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    // Decode one pair of consecutive states for candidate k of output pair `out`:
    // MCG/mul1 products advance linearly modulo 2^32 across branch states (existing kernel comment,
    // quantize_tiles_kernel.cuh), so the per-k step is one add on the products.
    auto decode_pair = [&](uint32_t& p0, uint32_t& p1, int state0) -> half2
    {
        if constexpr (cb == 1)
        {
            constexpr uint32_t product_step = 0xCBAC1FEDu << Kr;
            p0 += product_step;
            p1 += product_step;
            return decode_mcg_product_2(p0, p1);
        }
        else if constexpr (cb == 2)
        {
            constexpr uint32_t product_step = 0x83DCD12Du << Kr;
            p0 += product_step;
            p1 += product_step;
            return decode_mul1_product_2(p0, p1);
        }
        else
        {
            return decode_3inst_2<cb>(state0, state0 + 1);
        }
    };

    auto init_pair = [&](uint32_t& p0, uint32_t& p1, int out) -> half2
    {
        if constexpr (cb == 1)
        {
            p0 = mul_const_u32<0xCBAC1FEDu>(out);
            p1 = p0 + 0xCBAC1FEDu;
            return decode_mcg_product_2(p0, p1);
        }
        else if constexpr (cb == 2)
        {
            p0 = (uint32_t) out * 0x83DCD12Du;
            p1 = p0 + 0x83DCD12Du;
            return decode_mul1_product_2(p0, p1);
        }
        else
        {
            return decode_3inst_2<cb>(out, out + 1);
        }
    };

    // Pack G branch indices (K bits each, candidate k of each owned output) into one aligned word.
    auto store_edges = [&](int ri, int out, const uint32_t* best_k)
    {
        uint8_t* row_ptr = temp_edges + (int64_t) edges_bytes * ri;
        if constexpr (K == 2)         // 8 edges x 2 bits = 16-bit word
        {
            uint32_t b = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                b |= ((best_k[j] & 3u) | ((best_k[j] >> 14) & 0xcu)) << (4 * j);   // per-half k0|k1<<16
            reinterpret_cast<uint16_t*>(row_ptr)[out >> 3] = (uint16_t) b;
        }
        else if constexpr (K == 3)    // 8 edges x 4 bits = 32-bit word
        {
            uint32_t b = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                b |= ((best_k[j] & 15u) | ((best_k[j] >> 12) & 0xf0u)) << (8 * j);
            reinterpret_cast<uint32_t*>(row_ptr)[out >> 3] = b;
        }
        else                          // K == 4: 4 edges x 4 bits = 16-bit word
        {
            uint32_t b = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                b |= ((best_k[j] & 15u) | ((best_k[j] >> 12) & 0xf0u)) << (8 * j);
            reinterpret_cast<uint16_t*>(row_ptr)[out >> 2] = (uint16_t) b;
        }
    };

    auto forward = [&](int roll, int pre_state)
    {
        auto run_step = [&](int ri, auto is_first)
        {
            constexpr bool first_step = decltype(is_first)::value;
            half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;
            const half2 w = __half2half2(sh_input_tile[ri]);

            for (int out = G * thread; out < edges; out += G * NT)
            {
                constexpr int NP = G / 2;                       // half2 pairs owned
                uint32_t p0[NP], p1[NP];
                half2 dec[NP];
                #pragma unroll
                for (int j = 0; j < NP; ++j) dec[j] = init_pair(p0[j], p1[j], out + 2 * j);

                // Predecessor of an output pair for candidate k:
                // pred = (k << (16 - 2K)) | (out_j >> K). The two outputs of a half2 pair always
                // share pred (they differ only in bit 0, discarded by >> K for K >= 2).
                auto err_for = [&](int j, int k) -> half2
                {
                    const int out_j = out + 2 * j;
                    const int state0 = (k << Kr) | out_j;
                    half2 d = __hsub2(decode_pair(p0[j], p1[j], state0), w);
                    const int pred = (k << (16 - 2 * K)) | (out_j >> K);
                    if constexpr (first_step)
                    {
                        half2 err = __hmul2(d, d);
                        if (pre_state >= 0 && pred != pre_state) err = __half2half2(H_INF);
                        return err;
                    }
                    else
                    {
                        return __hfma2(d, d, __half2half2(temp_costs_inc[pred]));
                    }
                };

                half2 best[NP];
                uint32_t best_k[NP];
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    const int out_j = out + 2 * j;
                    half2 d = __hsub2(dec[j], w);
                    if constexpr (first_step)
                    {
                        best[j] = __hmul2(d, d);
                        if (pre_state >= 0 && (out_j >> K) != pre_state) best[j] = __half2half2(H_INF);
                    }
                    else
                    {
                        best[j] = __hfma2(d, d, __half2half2(temp_costs_inc[out_j >> K]));
                    }
                    best_k[j] = 0;
                }

                #pragma unroll
                for (int k = 1; k < max_q; ++k)
                {
                    const uint32_t k_pack = (uint32_t) k | ((uint32_t) k << 16);
                    #pragma unroll
                    for (int j = 0; j < NP; ++j)
                        qt_fast::keep_min(err_for(j, k), k_pack, best[j], best_k[j]);
                }

                if constexpr (G == 8)
                {
                    uint4 v;
                    v.x = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[0]);
                    v.y = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[1]);
                    v.z = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[2]);
                    v.w = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[3]);
                    reinterpret_cast<uint4*>(temp_costs)[out >> 3] = v;
                }
                else
                {
                    uint2 v;
                    v.x = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[0]);
                    v.y = (uint32_t) *reinterpret_cast<const uint32_t*>(&best[1]);
                    reinterpret_cast<uint2*>(temp_costs)[out >> 2] = v;
                }

                // First pass traces back only to position 0: the rolled second half's history is never read
                if (pre_state >= 0 || ri < L / 2) store_edges(ri, out, best_k);
            }
            __syncthreads();
        };

        run_step(ring(0, roll), std::true_type{});
        for (int i = 1; i < L; ++i)
            run_step(ring(i, roll), std::false_type{});
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
        if ((thread & 31) == 0) ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    // Unpack the stored branch k of `edge` in step row ri (inverse of store_edges)
    auto branch_at = [&](int ri, int edge) -> int
    {
        const uint8_t* row_ptr = temp_edges + (int64_t) edges_bytes * ri;
        if constexpr (K == 2)
            return (reinterpret_cast<const uint16_t*>(row_ptr)[edge >> 3] >> ((edge & 7) * 2)) & 3;
        else if constexpr (K == 3)
            return (reinterpret_cast<const uint32_t*>(row_ptr)[edge >> 3] >> ((edge & 7) * 4)) & 15;
        else
            return (reinterpret_cast<const uint16_t*>(row_ptr)[edge >> 2] >> ((edge & 3) * 4)) & 15;
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int branch = branch_at(ri, edge) & (max_q - 1);
                // Literal reconstruction math, exl3-fast-quant quantize_tiles_kernel.cuh
                const int prev_edge = (branch << (16 - 2 * K)) | (edge >> K);
                const int encoded = (branch << Kr) | edge;
                edge = prev_edge;
                if (write) sh_encoded[ri] = (uint16_t) encoded;
                else if (ri == 0) break;
            }
            sh_idx[0] = edge;
        }
        __syncthreads();
        if (write)
        {
            if (thread < L)
            {
                const uint16_t enc = sh_encoded[thread];
                output_indices[thread] = enc;
                output_tile[thread] = __half2float(decode_3inst<cb>(enc));
            }
        }
        return sh_idx[0];
    };

    forward(L / 2, -1);
    int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}