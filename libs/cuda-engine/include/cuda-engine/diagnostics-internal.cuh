#pragma once

#include "cuda-engine/cuda-engine.h"
#include "cuda-engine/impMPM-internal.cuh"

// ============================================================================
// Tier 3 diagnostics (diag build only)
//
//   iterDiagnosticsKernel    — before each outer iteration k (0 … OUTER_ITERS − 1):
//                              residual of the iterate that iteration reads.
//   substepDiagnosticsKernel — after projectionKernel, once per substep:
//                              final residual (sample OUTER_ITERS + 1), Σb², fluid counts,
//                              and the solver–projection mismatch e = b′ − r.
//
// Both kernels share the gate, the cell gather, k_f and the stencil through diag::,
// which is also the function to fold into iterKernel once k_f is plumbed in.
// Replaces the earlier standalone iterDiagnosticsKernel (and its global GATED_CELL_TYPE).
// ============================================================================

namespace diag
{
using namespace eng;

constexpr int32_t ITER_DIAG_BLOCKSIZE = 512;
constexpr int32_t ITER_DIAG_BLOCKS    = SATURATION / ITER_DIAG_BLOCKSIZE;
constexpr int32_t ITER_DIAG_WARPS     = ITER_DIAG_BLOCKSIZE / 32;

__global__ void __launch_bounds__(ITER_DIAG_BLOCKSIZE, ITER_DIAG_BLOCKS) iterDiagnosticsKernel(
    const int32_t iter,
    const int32_t substep,
    // Diagnostics fields
    float* __restrict__ body_r2_sum,
    float* __restrict__ body_r_max,
    float* __restrict__ seam_r2_sum,
    float* __restrict__ seam_r_max,
    // impMPM fields
    const float* __restrict__ p_hat,   // Pre-offset to the buffer iterKernel `iter` reads
    const float* __restrict__ b,
    const uint8_t* __restrict__ cell_type,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status
);

constexpr int32_t SS_DIAG_BLOCKSIZE = 512;
constexpr int32_t SS_DIAG_BLOCKS    = SATURATION / SS_DIAG_BLOCKSIZE;
constexpr int32_t SS_DIAG_WARPS     = SS_DIAG_BLOCKSIZE / 32;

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
);

constexpr int32_t BULK_DIAG_BLOCKSIZE = 256;
constexpr int32_t BULK_DIAG_BLOCKS    = SATURATION / BULK_DIAG_BLOCKSIZE;

__global__ void __launch_bounds__(BULK_DIAG_BLOCKSIZE, BULK_DIAG_BLOCKS) bulkDiagnosticsKernel(
    // Diagnostics fields
    int32_t* __restrict__ fld_count, // no. fluid cells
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
);

// Type given to cells the gather skips (gated-off or OOB neighbours, halo corners).
// Must match how iterKernel treats the same cells.
constexpr uint8_t GATED_CELL_TYPE = AIR;

__device__ __forceinline__ int32_t cellIdx(
    int32_t i,
    int32_t j
)
{ return getFlatIdx<CELL_GRID_WIDTH>(i, j); }
__device__ __forceinline__ int32_t uIdx(
    int32_t i,
    int32_t j
)
{ return getFlatIdx<U_GRID_WIDTH>(i, j); }
__device__ __forceinline__ int32_t vIdx(
    int32_t i,
    int32_t j
)
{ return getFlatIdx<V_GRID_WIDTH>(i, j); }

// Inner-grid coordinates (0 … N−1). Body = not on the ring adjacent to the halo.
__device__ __forceinline__ bool isBody(
    int32_t i,
    int32_t j
)
{ return i > 0 && j > 0 && i < INNER_GRID_WIDTH - 1 && j < INNER_GRID_WIDTH - 1; }

// Same participation rule as iterKernel: status 2, or status 1 with inner fluid.
__device__ __forceinline__ bool isSolved(
    int32_t status,
    bool any_fluid
)
{ return (status > 1) || ((status == 1) && any_fluid); }

struct SumOp
{
    template <typename T>
    __device__ __forceinline__ T operator()(
        T a,
        T b
    ) const
    { return a + b; }
};
struct MaxOp
{
    __device__ __forceinline__ float operator()(
        float a,
        float b
    ) const
    { return fmaxf(a, b); }
};

struct BinAcc
{
    float r2_sum  = 0.f;
    float r_max   = 0.f;
    float b2_sum  = 0.f;
    float e2_sum  = 0.f;
    float e_max   = 0.f;
    int32_t count = 0;
};

} // namespace diag