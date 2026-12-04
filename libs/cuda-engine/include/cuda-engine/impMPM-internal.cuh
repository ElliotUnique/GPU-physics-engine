#pragma once
// Standard libs
#include <cstdint>
// My libs
#include "common/umbrella.h"
#include "cuda-engine.h"

enum
{
    SOLID = 0,
    FLUID = 1,
    AIR   = 2
};

enum
{
    RED   = 0,
    BLACK = 1
};

// ===== Dials =====================================================================
// Physics
constexpr float GRAVITY      = 1800.f;
constexpr float NU           = 160.f; // Kinematic Viscosity, i.e. viscosity / material density
constexpr float FRICTION     = 0.5f;
constexpr float BETA         = 0.001f; // Scales the target divergence in the derivation of b
constexpr float MIN_TGT_DIV  = -1.f;
constexpr float OMEGA        = 1.f;
constexpr float COARSE_OMEGA = 1.85f;
constexpr float FLUID_THRESH = 0.45f; // Fraction of RHO_0. Set between [0,1]
constexpr bool PROJECTED     = true;
constexpr float MIN_PRESSURE = 0.f; // Activated and deactivated by PROJECTED

// ===== Constants ==================================================================
// Physics
constexpr float DT        = TICK_DT / eng::IMP_SUBSTEPS;
constexpr float DX        = (float)eng::IMP_CELL_DIM;
constexpr float INV_DX    = 1.f / DX;
constexpr float VEL_MAX   = DX / DT;
constexpr float M_MAX     = 10.f;
constexpr float RHO_0     = (float)eng::PPC * MASS / (DX * DX);
constexpr float INV_RHO_0 = 1.f / RHO_0;
// Float-to-fixed point conversion
constexpr float prevFloat(float x) // Computes the largest float-representable value < x
{
    float p = 1.f;
    while (p * 2.f <= x) { p *= 2.f; }
    while (p > x) { p *= 0.5f; }
    return x - ((x == p) ? p * 0x1p-24f : p * 0x1p-23f);
}
constexpr float CHUNK_UB      = prevFloat((float)eng::INNER_GRID_WIDTH * DX);
constexpr float particle_max  = 36.f;
constexpr float w_max         = 0.75f;
constexpr float C_DPOS_MAX    = 10.f;
constexpr float margin        = 30.f;
constexpr float F2I_MASS_CAST = 0x1p31f / (margin * particle_max * w_max * M_MAX);
constexpr float F2I_MOM_CAST  = 0x1p31f / (margin * particle_max * w_max * (VEL_MAX + C_DPOS_MAX));

// ===== Device Functions ===========================================================

__device__ __forceinline__ void
P2G(Fixed* s_u_vel,
    Fixed* s_u_mass,
    Fixed* s_v_vel,
    Fixed* s_v_mass,
    const float2 pos,
    const float2 vel,
    const float4 C);

__device__ __forceinline__ int2 getChunkNbr(
    int2 chunk, // (X, Y) coords in 2D memory/toroidal space
    int2 nbr    // (X, Y) coords relative to chunk
);

__device__ __forceinline__ int3 neighbourHaloIndex(
    int2 cell, // (x,y) indices of my assigned subgrid cell
    int2 nbr,  // (x,y) indices of my target neighbour relative to my chunk
    int2 chunk // (x,y) indices of my chunk in toroidal space
);

constexpr __device__ float getInvDiag(const uint8_t diag);

__device__ __forceinline__ float getb(
    const int32_t i,
    const int32_t j,
    const float rho,
    const float* __restrict__ s_u_vel,
    const float* __restrict__ s_v_vel
);

__device__ __forceinline__ void gaussSeidelPass(
    float* s_press,
    const uint8_t* s_diag,
    const float* s_wb,
    const float* s_nbr_press,
    const int32_t i,
    const int32_t j
);

__device__ __forceinline__ bool
G2P(const int32_t idx,
    float* pos,
    float* __restrict__ vel_x,
    float* __restrict__ vel_y,
    float* __restrict__ C_11,
    float* __restrict__ C_12,
    float* __restrict__ C_21,
    float* __restrict__ C_22,
    const float* __restrict__ s_u_face,
    const float* __restrict__ s_v_face);

__device__ __forceinline__ void logMigrants(
    const int32_t point,
    int32_t* __restrict__ s_mig_count,
    int16_t* __restrict__ s_mig_list,
    int32_t x_zone,
    int32_t y_zone,
    float* __restrict__ p_x,
    float* __restrict__ p_y,
    // Debug fields
    int32_t& p_clamped
);

__device__ __forceinline__ void generateTailBitmask(
    Bitmask* __restrict__ s_tail_mask,
    int32_t* __restrict__ s_hole_ctr,
    int16_t* __restrict__ s_hole,
    const int32_t num_points,
    const int32_t tot,
    const int16_t* s_mig_list
);

__device__ __forceinline__ int32_t tailPrefSum(const Bitmask tail_mask);

__device__ __forceinline__ void matchHolesToRemainers(
    int16_t* __restrict__ s_rem_list,
    const Bitmask tail_mask,
    const int32_t pref,
    const int32_t tot,
    const int32_t num_points
);

__device__ __forceinline__ void movePoint(
    float* __restrict__ pos_x,
    float* __restrict__ pos_y,
    float* __restrict__ vel_x,
    float* __restrict__ vel_y,
    float* __restrict__ C_11,
    float* __restrict__ C_12,
    float* __restrict__ C_21,
    float* __restrict__ C_22,
    const int32_t src_idx,
    const int32_t dst_idx
);

// Gated 3×3 neighbour table (same gate as iterKernel/projection); entry 4 is this chunk.
// Caller must __syncthreads() before reading it.
__device__ __forceinline__ void buildNbrTable(
    const int2 chunk,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status,
    int8_t* s_nbr_status,
    int32_t* s_nbr_base
);

// Loads the chunk's full cell sub-grid into smem: own inner cells from own storage, halo cells
// from the neighbour's own inner cells (gated). Air is stored as p = 0 (Dirichlet); solid faces
// get k_f = 0, so solid pressure is never read. Caller must __syncthreads() afterwards.
template <int32_t BLOCKSIZE>
__device__ __forceinline__ void gatherPressureStencil(
    const float* __restrict__ p_hat,
    const uint8_t* __restrict__ cell_type,
    const int8_t* s_nbr_status,
    const int32_t* s_nbr_base,
    uint8_t* s_type,
    float* s_press
);

// Coefficient of the face shared by cell (c_i, c_j) and its neighbour (n_i, n_j).
// Today: 0 if the neighbour is solid (face blocked), 1 otherwise.
// Later: a read from the per-face x/y coefficient arrays written by the grid kernel,
// indexed by the face itself so both cells see the same value.
__device__ __forceinline__ float faceCoeff(
    const uint8_t* s_type,
    int32_t c_i,
    int32_t c_j,
    int32_t n_i,
    int32_t n_j
);

// r = b − A * p, with (A * p)_c = sum_faces k_f * (p_c − p_n). Face order: −x, −y, +y, +x.
__device__ __forceinline__ float residualAt(
    const uint8_t* s_type,
    const float* s_press,
    int32_t c_i,
    int32_t c_j,
    float b_c
);