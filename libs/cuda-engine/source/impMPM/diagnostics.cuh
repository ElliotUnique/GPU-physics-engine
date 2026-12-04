// This file is a part of the impMPM.cu translation unit due to its use getChunkNbr which is defined in
// impMPM.cu and uses the __constant__ variable c_torus.

#pragma once
// CUDA libs
#include <cuda_fp16.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/cuda-engine.h"
#include "cuda-engine/cuda-internal.cuh"
#include "cuda-engine/diagnostics-internal.cuh"
#include "cuda-engine/impMPM-internal.cuh"

namespace diag
{
// ===== Kernels =============================================================================

__global__ void __launch_bounds__(ITER_DIAG_BLOCKSIZE, ITER_DIAG_BLOCKS) iterDiagnosticsKernel(
    const int32_t iter,
    const int32_t substep,
    // Diagnostics fields
    float* __restrict__ body_r_sq_sum,
    float* __restrict__ body_r_max,
    float* __restrict__ seam_r_sq_sum,
    float* __restrict__ seam_r_max,
    // impMPM fields
    const float* __restrict__ p_hat,   // Pre-offset to the buffer iterKernel `iter` reads
    const float* __restrict__ b,
    const uint8_t* __restrict__ cell_type,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status
)
{
    constexpr int32_t INNER_PER_THREAD =
        (INNER_GRID_WIDTH * INNER_GRID_WIDTH + ITER_DIAG_BLOCKSIZE - 1) / ITER_DIAG_BLOCKSIZE;

    __shared__ int8_t s_nbr_status[9];
    __shared__ int32_t s_nbr_base[9];
    __shared__ uint8_t s_type[CELL_GRID_SIZE];
    __shared__ float s_press[CELL_GRID_SIZE];
    __shared__ float s_scratch[ITER_DIAG_WARPS];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t diag_idx  = (chunk_num * IMP_SUBSTEPS + substep) * (OUTER_ITERS + 1) + iter;
    const bool any_fluid    = fluid_status[chunk_num];

    buildNbrTable(chunk, chunk_status, fluid_status, s_nbr_status, s_nbr_base);
    __syncthreads();

    // Non-participating chunk: plain stores, so every slot is overwritten each tick
    if (!isSolved(s_nbr_status[4], any_fluid)) {
        if (tid == 0) {
            body_r_sq_sum[diag_idx] = 0.f;
            body_r_max[diag_idx]    = 0.f;
            seam_r_sq_sum[diag_idx] = 0.f;
            seam_r_max[diag_idx]    = 0.f;
        }
        return;
    }

    gatherPressureStencil<ITER_DIAG_BLOCKSIZE>(p_hat, cell_type, s_nbr_status, s_nbr_base, s_type, s_press);
    __syncthreads();

    const int32_t cell_base = s_nbr_base[4];
    BinAcc body, seam;
    auto addTo = [](BinAcc& a, float r)
    {
        a.r2_sum += r * r;
        a.r_max   = fmaxf(a.r_max, fabsf(r));
    };

    int32_t i = tid % INNER_GRID_WIDTH;
    int32_t j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < INNER_PER_THREAD; ++c) {
        if (j >= INNER_GRID_WIDTH) { break; }
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = cellIdx(c_i, c_j);
        if (s_type[cell] == FLUID) { // World boundary-adjacent cells are classified as SOLID
            const float r = residualAt(s_type, s_press, c_i, c_j, b[cell_base + cell]);
            if (isBody(i, j)) {
                addTo(body, r);
            } else {
                addTo(seam, r);
            }
        }
        indexStep2D<ITER_DIAG_BLOCKSIZE, INNER_GRID_WIDTH>(i, j);
    }

    const float body_r2   = blockReduce<ITER_DIAG_WARPS>(body.r2_sum, s_scratch, SumOp{});
    const float body_rmax = blockReduce<ITER_DIAG_WARPS>(body.r_max, s_scratch, MaxOp{});
    const float seam_r2   = blockReduce<ITER_DIAG_WARPS>(seam.r2_sum, s_scratch, SumOp{});
    const float seam_rmax = blockReduce<ITER_DIAG_WARPS>(seam.r_max, s_scratch, MaxOp{});
    if (tid == 0) {
        body_r_sq_sum[diag_idx] = body_r2;
        body_r_max[diag_idx]    = body_rmax;
        seam_r_sq_sum[diag_idx] = seam_r2;
        seam_r_max[diag_idx]    = seam_rmax;
    }
}

__global__ void __launch_bounds__(SS_DIAG_BLOCKSIZE, SS_DIAG_BLOCKS) substepDiagnosticsKernel(
    const int32_t substep,
    // Diagnostic fields
    float* __restrict__ g_body_r2_sum,
    float* __restrict__ g_body_r_max,
    float* __restrict__ g_body_b2_sum,
    float* __restrict__ g_body_proj_err2_sum,
    float* __restrict__ g_body_proj_err_max,
    int32_t* __restrict__ g_body_fluid_count,
    float* __restrict__ g_seam_r2_sum,
    float* __restrict__ g_seam_r_max,
    float* __restrict__ g_seam_b2_sum,
    float* __restrict__ g_seam_proj_err2_sum,
    float* __restrict__ g_seam_proj_err_max,
    int32_t* __restrict__ g_seam_fluid_count,
    // impMPM fields
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status,
    const uint8_t* __restrict__ cell_type,
    const float* __restrict__ p_hat,   // Final buffer of the solve (!pp for odd OUTER_ITERS)
    const float* __restrict__ b,
    const float* __restrict__ u_vel,   // Projected
    const float* __restrict__ v_vel,   // Projected
    const float* __restrict__ u_mass,
    const float* __restrict__ v_mass
)
{
    constexpr int32_t INNER_PER_THREAD =
        (INNER_GRID_WIDTH * INNER_GRID_WIDTH + SS_DIAG_BLOCKSIZE - 1) / SS_DIAG_BLOCKSIZE;

    __shared__ int8_t s_nbr_status[9];
    __shared__ int32_t s_nbr_base[9];
    __shared__ uint8_t s_type[CELL_GRID_SIZE];
    __shared__ float s_press[CELL_GRID_SIZE];
    __shared__ float s_scratch[SS_DIAG_WARPS];
    __shared__ int32_t s_iscratch[SS_DIAG_WARPS];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t diag_idx  = chunk_num * IMP_SUBSTEPS + substep;
    const bool any_fluid    = fluid_status[chunk_num];

    auto writeSlot = [&](const BinAcc& bo, const BinAcc& se)
    {
        const int32_t final_idx  = (chunk_num * IMP_SUBSTEPS + substep) * (OUTER_ITERS + 1) + OUTER_ITERS;
        g_body_r2_sum[final_idx] = bo.r2_sum;
        g_body_r_max[final_idx]  = bo.r_max;
        g_body_b2_sum[diag_idx]  = bo.b2_sum;
        g_body_proj_err2_sum[diag_idx] = bo.e2_sum;
        g_body_proj_err_max[diag_idx]  = bo.e_max;
        g_body_fluid_count[diag_idx]   = bo.count;
        g_seam_r2_sum[final_idx]       = se.r2_sum;
        g_seam_r_max[final_idx]        = se.r_max;
        g_seam_b2_sum[diag_idx]        = se.b2_sum;
        g_seam_proj_err2_sum[diag_idx] = se.e2_sum;
        g_seam_proj_err_max[diag_idx]  = se.e_max;
        g_seam_fluid_count[diag_idx]   = se.count;
    };

    buildNbrTable(chunk, chunk_status, fluid_status, s_nbr_status, s_nbr_base);
    __syncthreads();

    const int32_t status = s_nbr_status[4];
    if (!isSolved(status, any_fluid)) {
        if (tid == 0) { writeSlot(BinAcc{}, BinAcc{}); }
        return;
    }
    const bool projected = (status == 2); // Block-uniform

    gatherPressureStencil<SS_DIAG_BLOCKSIZE>(p_hat, cell_type, s_nbr_status, s_nbr_base, s_type, s_press);
    __syncthreads();

    // Own-chunk faces only: the copies G2P reads, including both seam faces of each edge cell
    const int32_t cell_base = s_nbr_base[4];
    const int32_t face_base = chunk_num * FACE_GRID_SIZE;
    const float* u          = u_vel + face_base;
    const float* v          = v_vel + face_base;
    const float* um         = u_mass + face_base;
    const float* vm         = v_mass + face_base;

    BinAcc body, seam;
    auto addTo = [](BinAcc& a, float r, float b_c, float e)
    {
        a.r2_sum += r * r;
        a.r_max   = fmaxf(a.r_max, fabsf(r));
        a.b2_sum += b_c * b_c;
        a.e2_sum += e * e;
        a.e_max   = fmaxf(a.e_max, fabsf(e));
        ++a.count;
    };

    int32_t i = tid % INNER_GRID_WIDTH;
    int32_t j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < INNER_PER_THREAD; ++c) {
        if (j >= INNER_GRID_WIDTH) { break; }
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = cellIdx(c_i, c_j);
        if (s_type[cell] == FLUID) { // Grid kernel's classification, incl. wall-adjacent SOLID override
            const float b_c = b[cell_base + cell];
            const float r   = residualAt(s_type, s_press, c_i, c_j, b_c);
            float e         = 0.f;
            if (projected) {
                const float u_m_0 = um[uIdx(c_i, c_j)];
                const float u_m_1 = um[uIdx(c_i + 1, c_j)];
                const float v_m_0 = vm[vIdx(c_i, c_j)];
                const float v_m_1 = vm[vIdx(c_i, c_j + 1)];

                const float rho = (u_m_0 + u_m_1 + v_m_0 + v_m_1) * INV_DX * INV_DX * 0.25f;
                e = getb(c_i, c_j, rho, u, v) - r; // b′ − r: zero to rounding if projection matches A
            }
            if (isBody(i, j)) {
                addTo(body, r, b_c, e);
            } else {
                addTo(seam, r, b_c, e);
            }
        }
        indexStep2D<SS_DIAG_BLOCKSIZE, INNER_GRID_WIDTH>(i, j);
    }

    auto reduceBin = [&](const BinAcc& a)
    {
        BinAcc out;
        out.r2_sum = blockReduce<SS_DIAG_WARPS>(a.r2_sum, s_scratch, SumOp{});
        out.r_max  = blockReduce<SS_DIAG_WARPS>(a.r_max, s_scratch, MaxOp{});
        out.b2_sum = blockReduce<SS_DIAG_WARPS>(a.b2_sum, s_scratch, SumOp{});
        out.e2_sum = blockReduce<SS_DIAG_WARPS>(a.e2_sum, s_scratch, SumOp{});
        out.e_max  = blockReduce<SS_DIAG_WARPS>(a.e_max, s_scratch, MaxOp{});
        out.count  = blockReduce<SS_DIAG_WARPS>(a.count, s_iscratch, SumOp{});
        return out;
    };
    const BinAcc body_total = reduceBin(body);
    const BinAcc seam_total = reduceBin(seam);
    if (tid == 0) { writeSlot(body_total, seam_total); }
}

__global__ void __launch_bounds__(BULK_DIAG_BLOCKSIZE, BULK_DIAG_BLOCKS) bulkDiagnosticsKernel(
    // Diagnostics fields
    int32_t* __restrict__ fld_count, // no. FLUID cells
    float* __restrict__ fill_frac_sum,
    float* __restrict__ fill_frac_sum_sq,
    float* __restrict__ fill_frac_max,
    float* __restrict__ pressure_sum,
    float* __restrict__ pressure_min,
    float* __restrict__ pressure_max,
    float* __restrict__ KE,
    float* __restrict__ max_speed,
    // impMPM fields
    const int32_t* __restrict__ chunk_pop,
    const int32_t* __restrict__ migrant_pop,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status,
    const uint8_t* __restrict__ cell_type,
    const float* __restrict__ u_mass,
    const float* __restrict__ v_mass,
    const float* __restrict__ p_hat,
    const float* __restrict__ vel_x,
    const float* __restrict__ vel_y
)
{
    constexpr int32_t WARPS_PER_BLOCK = BULK_DIAG_BLOCKSIZE / 32;

    constexpr auto cellIdx = [](int32_t i, int32_t j) { return getFlatIdx<CELL_GRID_WIDTH>(i, j); };
    constexpr auto uIdx    = [](int32_t i, int32_t j) { return getFlatIdx<U_GRID_WIDTH>(i, j); };
    constexpr auto vIdx    = [](int32_t i, int32_t j) { return getFlatIdx<V_GRID_WIDTH>(i, j); };

    const int32_t tid       = threadIdx.x;
    const int32_t lane      = tid & 31;
    const int32_t warp      = tid >> 5;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * gridDim.x;
    const int8_t status     = chunk_status[chunk_num];
    const int32_t num_migs  = migrant_pop[chunk_num];
    const bool any_fluid    = fluid_status[chunk_num];

    // Gather particle-based diagnostics
    const int32_t num_residents     = chunk_pop[chunk_num];
    const int32_t num_points        = num_residents + num_migs;
    const int32_t p_base            = chunk_num * IMP_CHUNK_CAP;
    const int32_t resident_headroom = RESIDENT_CAP - num_residents;

    constexpr int32_t roll = 6;
    float sq_sum = 0.f, sq_max = 0.f;
    for (int32_t first = tid; first < num_points; first += roll * BULK_DIAG_BLOCKSIZE) {
        float2 v[roll];
#pragma unroll
        for (int32_t p = 0; p < roll; ++p) {
            const int32_t pt = first + p * BULK_DIAG_BLOCKSIZE;
            v[p]             = make_float2(0.f, 0.f);
            if (pt < num_points) {
                const int32_t idx = p_base + pt + (pt >= num_residents ? resident_headroom : 0);
                v[p].x            = vel_x[idx];
                v[p].y            = vel_y[idx];
            }
        }
#pragma unroll
        for (int32_t p = 0; p < roll; ++p) {
            const float s2  = v[p].x * v[p].x + v[p].y * v[p].y;
            sq_sum         += s2;
            sq_max          = fmaxf(sq_max, s2);
        }
    }

    __shared__ float s_sq_sum[WARPS_PER_BLOCK];
    __shared__ float s_sq_max[WARPS_PER_BLOCK];
    sq_sum = warpReduceSum(sq_sum);
    sq_max = warpReduceMax(sq_max);
    if (lane == 0) {
        s_sq_sum[warp] = sq_sum;
        s_sq_max[warp] = sq_max;
    }
    __syncthreads();
    if (warp == 0) {
        float a = (lane < WARPS_PER_BLOCK) ? s_sq_sum[lane] : 0.f;
        float b = (lane < WARPS_PER_BLOCK) ? s_sq_max[lane] : 0.f;
        a       = warpReduceSum(a);
        b       = warpReduceMax(b);
        if (lane == 0) {
            KE[chunk_num]        = 0.5f * MASS * a;
            max_speed[chunk_num] = sqrtf(b);
        }
    }

    // Gather grid-based diagnostics
    const bool invalid_chunk = (status <= 0) || !any_fluid;
    if (invalid_chunk) {
        if (tid < INNER_GRID_WIDTH) {
            const int32_t idx     = (chunk.y * INNER_GRID_WIDTH + tid) * IMP_X_CHUNKS + chunk.x;
            fld_count[idx]        = 0;
            fill_frac_sum[idx]    = 0.f;
            fill_frac_sum_sq[idx] = 0.f;
            fill_frac_max[idx]    = 0.f;
            pressure_sum[idx]     = 0.f;
            pressure_min[idx]     = NAN;
            pressure_max[idx]     = NAN;
        }
        return;
    }
    const int32_t f_base = chunk_num * FACE_GRID_SIZE;
    const int32_t c_base = chunk_num * CELL_GRID_SIZE;
    for (int32_t j = warp; j < INNER_GRID_WIDTH; j += WARPS_PER_BLOCK) {
        float f_sum = 0.f, f_sq = 0.f, f_max = 0.f;
        float p_sum = 0.f, p_min = FLT_MAX, p_max = -FLT_MAX;
        int32_t n = 0;
        for (int32_t i = lane; i < INNER_GRID_WIDTH; i += 32) {
            const int32_t c_i = i + HALO, c_j = j + HALO;
            const int32_t cell = cellIdx(c_i, c_j);
            const uint32_t t   = cell_type[c_base + cell];
            const float p      = p_hat[c_base + cell];
            const float u_m_0  = u_mass[f_base + uIdx(c_i, c_j)];
            const float u_m_1  = u_mass[f_base + uIdx(c_i + 1, c_j)];
            const float v_m_0  = v_mass[f_base + vIdx(c_i, c_j)];
            const float v_m_1  = v_mass[f_base + vIdx(c_i, c_j + 1)];

            const bool is_fluid  = (t & 0xF) == 1;
            n                   += is_fluid;
            const float rho      = is_fluid ? (u_m_0 + u_m_1 + v_m_0 + v_m_1) * INV_DX * INV_DX * 0.25f : 0.f;
            const float fill     = rho * INV_RHO_0;
            if (is_fluid) {
                f_sum += fill;
                f_sq  += fill * fill;
                f_max  = fmaxf(f_max, fill);
                p_sum += p;
                p_min  = fminf(p_min, p);
                p_max  = fmaxf(p_max, p);
            }
        }
        f_sum = warpReduceSum(f_sum);
        f_sq  = warpReduceSum(f_sq);
        f_max = warpReduceMax(f_max);
        p_sum = warpReduceSum(p_sum);
        p_min = warpReduceMin(p_min);
        p_max = warpReduceMax(p_max);
        n     = warpReduceSum(n);
        if (lane == 0) {
            const int32_t row_idx     = (chunk.y * INNER_GRID_WIDTH + j) * IMP_X_CHUNKS + chunk.x;
            fill_frac_sum[row_idx]    = f_sum;
            fill_frac_sum_sq[row_idx] = f_sq;
            fill_frac_max[row_idx]    = f_max;
            pressure_sum[row_idx]     = p_sum;
            pressure_min[row_idx]     = (n > 0) ? p_min : NAN;
            pressure_max[row_idx]     = (n > 0) ? p_max : NAN;
            fld_count[row_idx]        = n;
        }
    }
}
} // namespace diag