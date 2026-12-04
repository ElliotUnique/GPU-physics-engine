#pragma once
// Standard libs
#include <cstdint>
// CUDA libs
// My libs
#include "common/umbrella.h"
#include "cuda-engine.h"
// #include "cuda-engine.h"

#if defined(__CUDA_ARCH__)
#define DEVICE_UNROLL _Pragma("unroll")
#else
#define DEVICE_UNROLL
#endif

namespace eng
{
// ===== Constants ==========================================================
// Physics
constexpr float GRAVITY    = 1200.f;
constexpr float DX         = (float)MPM_CELL_DIM;
constexpr float INV_DX     = 1.f / DX;
constexpr float DT         = TICK_DT / MPM_SUBSTEPS;
constexpr float REST_VOL   = 1.2f;
constexpr float STIFFNESS  = 1.2e5f;
constexpr float GAMMA      = 3.2f;
constexpr float MIN_PRESS  = 0.f * STIFFNESS;
constexpr float MAX_PRESS  = 10.f * STIFFNESS;
constexpr float SHEAR_VISC = 20.f;
constexpr float BULK_VISC  = 60.f;
constexpr float FRICTION   = 0.5f;
constexpr float J_MAX      = 10.f;

// constexpr size_t kAlignPadding = 2 << 10;

// ===== Kernels =================================================================

// Computes and applies each MP's momentum contributions to nodes in its 3x3 grid stencil. Each contribution
// sums the MP's actual momentum (vel[i] * kMass) with its affine momentum (derived from C) and internal
// stress (derived from J). The result is weighted by proximity to the target node, with nearer nodes
// rercieving a stronger signal. The particle's mass is accumulated to the grid separately, weighted by the
// same factor.
__global__ void P2GKernel(
    float4* grid,
    const float2* __restrict__ pos,
    const float2* __restrict__ vel,
    const float4* __restrict__ C,
    const float* __restrict__ J,
    int32_t* num_points
);

// Processes each node's data accumulated in P2GKernel, dividing its bulk momentum term by its bulk mass term
// to convert the units to a flat velocity, setting velocity/momentum fields to zero if the node is beyond
// mass term is 0. External forces such as gravity and velocity clamping at the boundaries are applied here.
__global__ void gridKernel(float4* grid);

// Derives each MP's updated state using the new velocity data gathered from nodes in its 3x3 grid stencil:
// vel[i] is resampled as the weighted sum of node velocities; pos[i] is incremented by vel[i] * dt and
// clamped within simulation bounds; new C[i] is derived from B (APIC's affine velocity moment); new F[i]
// becomes A * F[i] (where A = I + C[i] * dt); lastly, J[i] is multiplied by the determinant of A.
__global__ void G2PKernel(
    const float4* __restrict__ grid,
    float2* __restrict__ pos,
    float2* __restrict__ vel,
    float4* __restrict__ C,
    float4* __restrict__ F,
    float* __restrict__ J,
    size_t sim_w,
    size_t sim_h,
    int32_t* __restrict__ num_points
);
// Diagnostic: accumulates each MP's measured density (grid mass interpolated to the MP) and J-implied density
// (1/J), both as deviations from ref_density, into stats. Runs between gridKernel and G2PKernel.
__global__ void densitySampleKernel(
    const float4* __restrict__ grid,
    const float2* __restrict__ pos,
    const float* __restrict__ J,
    const int32_t* __restrict__ num_points,
    const float ref_density,
    MPMStats* __restrict__ stats
);
// Copies the positions and velocities of the MPs to the tick output buffer for the renderer to consume
__global__ void MPMOutputKernel(
    const float2* pos,
    const float2* vel,
    int32_t* num_points
);

// ===== Device Functions ======================================================

__device__ void particleToGrid(
    const float2 old_pos,
    const float2 vel,
    const float4 Q,
    float4* grid
);
__inline__ __device__ void handleOOB(
    float2& old_pos,
    float2& vel,
    int32_t sim_w,
    int32_t sim_h
);
__device__ void gridToParticle(
    const float4* grid,
    float2& old_pos,
    float2& vel,
    float4& C,
    float4& F,
    float& J,
    int32_t sim_w,
    int32_t sim_h
);
} // namespace eng