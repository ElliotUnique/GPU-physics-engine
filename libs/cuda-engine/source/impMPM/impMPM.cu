// CUDA libs
#include <cuda_fp16.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/cuda-engine.h"
#include "cuda-engine/cuda-internal.cuh"
#include "cuda-engine/diagnostics-internal.cuh"
#include "cuda-engine/impMPM-internal.cuh"

/*

Notes:
- Inbound migrants and residents are left UNMERGED at the end of the MPM tick. Any external process that uses
this data needs to handle this, or a small kernel needs to run after the substeps and merge the pools.
- Go back through impGridKernel and tweak indexing scheme to skip halo cells
- iterKernel has some very minor bank conflicts in the GS sweep for even grid widths. Solution requires
significant refactor - probably not worth it
- Propagate the fixed-point momentum arithmetic to haloMergeKernel and impGridKernel to keep the arithmetic
exact
- Change "axis" in P2G and G2P so that 0 -> x and 1 -> y
- logMigrants, impGridKernel and the migrant dispatch loop currently check scene edges for OOB chunks. They
should be changed to check chunk_status if I add in a halo of "real" OOB chunks
- Look into implicit viscosity

*/

using namespace eng;

// ===== Device global variables ===========================================

// Location of the tick output targets, modified by the host each tick to point to the next output
// destination.

__constant__ View c_output;
__constant__ int2 c_torus;

// ===== TickStaging =======================================================

__host__ void ImpMPMTickStaging::init(
    View initial_target,
    int2 initial_seams,
    cudaStream_t stream
)
{
    CUDACHECK(cudaMallocHost((void**)&staged, sizeof(Staged)));
    staged->target = initial_target;
    staged->torus  = initial_seams;
    outputTargetUpload(stream);
    torusUpload(stream);
}

__host__ void ImpMPMTickStaging::outputTargetUpload(cudaStream_t stream)
{
    CUDACHECK(
        cudaMemcpyToSymbolAsync(c_output, &staged->target, sizeof(View), 0, cudaMemcpyHostToDevice, stream)
    );
}

__host__ void ImpMPMTickStaging::torusUpload(cudaStream_t stream)
{
    CUDACHECK(
        cudaMemcpyToSymbolAsync(c_torus, &staged->torus, sizeof(int2), 0, cudaMemcpyHostToDevice, stream)
    );
}

// ===== Implicit MPM Kernels ==============================================

constexpr int32_t P2G_BLOCKSIZE = 512;
constexpr int32_t P2G_BLOCKS    = SATURATION / P2G_BLOCKSIZE;
constexpr int32_t P2G_BYTES     = 4 * FACE_GRID_SIZE * sizeof(float);
static_assert(P2G_BYTES <= SM_BYTES / P2G_BLOCKS);
__global__ __launch_bounds__(P2G_BLOCKSIZE, P2G_BLOCKS) void impP2GKernel(
    int32_t* __restrict__ chunk_pop,
    int32_t* __restrict__ migrant_pop,
    int8_t* __restrict__ chunk_status,
    float* __restrict__ u_face,
    float* __restrict__ u_mass,
    float* __restrict__ v_face,
    float* __restrict__ v_mass,
    float* __restrict__ pos_x,
    float* __restrict__ pos_y,
    const float* __restrict__ vel_x,
    const float* __restrict__ vel_y,
    const float* __restrict__ C_11,
    const float* __restrict__ C_12,
    const float* __restrict__ C_21,
    const float* __restrict__ C_22
)
{
    constexpr int32_t FACES_PER_THREAD  = (FACE_GRID_SIZE + P2G_BLOCKSIZE - 1) / P2G_BLOCKSIZE;
    constexpr int32_t POINTS_PER_THREAD = (RESIDENT_CAP + P2G_BLOCKSIZE - 1) / P2G_BLOCKSIZE;

    __shared__ Fixed s_u_vel[FACE_GRID_SIZE];
    __shared__ Fixed s_u_mass[FACE_GRID_SIZE];
    __shared__ Fixed s_v_vel[FACE_GRID_SIZE];
    __shared__ Fixed s_v_mass[FACE_GRID_SIZE];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * gridDim.x;
    const int32_t num_points =
        min(chunk_pop[chunk_num],
            RESIDENT_CAP); // Emitter process can increment chunk pop past capacity without
                           // writing anything. impGridKernel corrects this later.
    const int32_t num_migs = migrant_pop[chunk_num];
    const int32_t status   = chunk_status[chunk_num];

    int32_t nbr_res_pop = 0;
    int32_t nbr_mig_pop = 0;
    if ((tid < 9)) {
        const int32_t dx     = (tid % 3) - 1;
        const int32_t dy     = (tid / 3) - 1;
        const int2 dst_chunk = getChunkNbr({chunk.x, chunk.y}, {dx, dy});
        const int32_t dst    = dst_chunk.x + dst_chunk.y * IMP_X_CHUNKS;
        if (dst_chunk.x > -1) {
            nbr_res_pop = chunk_pop[dst];
            nbr_mig_pop = migrant_pop[dst];
        }
    }
    if (status == -1) { return; }

    const bool populated = num_points + num_migs > 0;
    bool contributing    = nbr_res_pop + nbr_mig_pop > 0;
    contributing         = __syncthreads_or(contributing);
    if (tid == 4) { chunk_status[chunk_num] = populated + contributing; }
    if (!contributing) { return; }

#pragma unroll
    for (int32_t i = 0; i < FACES_PER_THREAD; ++i) {
        const int32_t face = tid + i * P2G_BLOCKSIZE;
        if (face < FACE_GRID_SIZE) {
            s_u_vel[face]  = 0;
            s_u_mass[face] = 0;
            s_v_vel[face]  = 0;
            s_v_mass[face] = 0;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int32_t p = 0; p < POINTS_PER_THREAD; ++p) {
        int32_t point       = tid + p * P2G_BLOCKSIZE;
        const int32_t mig   = point - num_points;
        const bool mig_pool = mig >= 0;
        if (point >= num_points + num_migs) { break; }
        if (mig_pool && mig + num_points >= RESIDENT_CAP) { break; }

        const int32_t base = chunk_num * IMP_CHUNK_CAP;
        const int32_t idx  = base + (mig_pool ? mig + RESIDENT_CAP : point);
        const float4 C     = {C_11[idx], C_12[idx], C_21[idx], C_22[idx]};
        const float k   = DT * NU * 4.f * INV_DX * INV_DX; // This simplification relies on RHO_0 being purely
                                                           // volumetric with no mass dependence (which is the
                                                           // plan anyway), and NU being kinematic viscosity.
        const float s   = 1.f / (1.f + 2.f * k);
        const float d12 = 0.5f * (C.y + C.z); // strain (symmetric)
        const float w12 = 0.5f * (C.y - C.z); // rotation (antisymmetric), untouched
        const float4 C_prime = {C.x * s, d12 * s + w12, d12 * s - w12, C.w * s};
        const float2 pos     = {pos_x[idx], pos_y[idx]};
        const float2 vel     = {vel_x[idx], vel_y[idx]};

        if (mig_pool) {
            pos_x[point + base] = pos.x;
            pos_y[point + base] = pos.y;
        }

        P2G(s_u_vel, s_u_mass, s_v_vel, s_v_mass, pos, vel, C_prime);
    }
    __syncthreads();
#pragma unroll
    for (int32_t i = 0; i < FACES_PER_THREAD; ++i) {
        const int32_t face = tid + i * P2G_BLOCKSIZE;
        if (face >= FACE_GRID_SIZE) { break; }

        const int32_t idx = face + chunk_num * FACE_GRID_SIZE;
        u_face[idx]       = __int2float_rn(s_u_vel[face]) * (1 / F2I_MOM_CAST);
        u_mass[idx]       = __int2float_rn(s_u_mass[face]) * (1 / F2I_MASS_CAST);
        v_face[idx]       = __int2float_rn(s_v_vel[face]) * (1 / F2I_MOM_CAST);
        v_mass[idx]       = __int2float_rn(s_v_mass[face]) * (1 / F2I_MASS_CAST);
    }
}

constexpr int32_t HALO_OFFSET     = (2 * HALO + 1);
constexpr int32_t INTERIOR_OFFSET = (INNER_GRID_WIDTH - HALO_OFFSET);
constexpr int32_t CORNER_FACES    = HALO_OFFSET * HALO_OFFSET;
constexpr int32_t ROW_COL_FACES   = HALO_OFFSET * INTERIOR_OFFSET;
constexpr int32_t MERGE_BLOCKSIZE = 64;
constexpr int32_t MERGE_GRIDSIZE =
    (IMP_NUM_CHUNKS * (CORNER_FACES + 2 * ROW_COL_FACES) + MERGE_BLOCKSIZE - 1) / MERGE_BLOCKSIZE;
constexpr int32_t MERGE_BYTES  = 0;
constexpr int32_t MERGE_BLOCKS = SATURATION / MERGE_BLOCKSIZE;
static_assert(MERGE_BYTES <= SM_BYTES / MERGE_BLOCKS);
static_assert(CELL_GRID_SIZE == (INNER_GRID_WIDTH + 2 * HALO) * (INNER_GRID_WIDTH + 2 * HALO));
static_assert(INNER_GRID_WIDTH >= 2 * HALO + 1);

__global__ __launch_bounds__(MERGE_BLOCKSIZE, 32) void haloMergeKernel(
    float* __restrict__ u_face,
    float* __restrict__ u_mass,
    float* __restrict__ v_face,
    float* __restrict__ v_mass,
    const int8_t* __restrict__ chunk_status
)
{
    const int32_t tid          = threadIdx.x + blockIdx.x * blockDim.x;
    const int32_t group        = (int32_t)(tid >= IMP_NUM_CHUNKS * CORNER_FACES) +
                                 (int32_t)(tid >= IMP_NUM_CHUNKS * (ROW_COL_FACES + CORNER_FACES));
    const int32_t group_size   = group ? ROW_COL_FACES : CORNER_FACES;
    const int32_t group_offset = (group == 0) ? 0 :
                                 (group == 1) ? IMP_NUM_CHUNKS * CORNER_FACES :
                                                IMP_NUM_CHUNKS * (CORNER_FACES + ROW_COL_FACES);

    const int32_t g     = tid - group_offset;
    const int32_t t     = g % ((group == 0) ? CORNER_FACES : ROW_COL_FACES);
    const int32_t t_c   = t % ((group == 2) ? INTERIOR_OFFSET : HALO_OFFSET);
    const int32_t t_r   = t / ((group == 2) ? INTERIOR_OFFSET : HALO_OFFSET);
    const int32_t c_end = (int32_t)(t_c >= HALO + 1);
    const int32_t col   = t_c + HALO + ((group == 2) ? HALO + 1 : c_end * INTERIOR_OFFSET);
    const int32_t r_end = (int32_t)(t_r >= HALO + 1);
    const int32_t row   = t_r + HALO + ((group == 1) ? HALO + 1 : r_end * INTERIOR_OFFSET);
    const int2 cell     = {col, row};

    const int32_t chunk_num = g / group_size;
    if (chunk_num >= IMP_NUM_CHUNKS) { return; }

    // Gather and accumulate
    float4 faces{0};
    const int2 chunk    = {chunk_num % IMP_X_CHUNKS, chunk_num / IMP_X_CHUNKS};
    uint32_t status_log = 0u;
#pragma unroll
    for (int32_t i = 0; i <= 3; ++i) {
        const bool bit0 = i & 1;
        const bool bit1 = (i >> 1) & 1;
        if ((bit0 != bit1) && (group != 0)) { continue; }
        const int32_t dx  = (-1 + c_end * 2) * bit0 * (int32_t)(group != 2);
        const int32_t dy  = (-1 + r_end * 2) * bit1 * (int32_t)(group != 1);
        const int3 dst    = neighbourHaloIndex(cell, {dx, dy}, chunk);
        int8_t s          = (dst.z > -1) ? chunk_status[dst.z] : -1;
        const float umom  = (dst.x >= 0) ? u_face[dst.x] : 0.f;
        const float umass = (dst.x >= 0) ? u_mass[dst.x] : 0.f;
        const float vmom  = (dst.y >= 0) ? v_face[dst.y] : 0.f;
        const float vmass = (dst.y >= 0) ? v_mass[dst.y] : 0.f;
        if (s > 0) {
            faces.x += umom;
            faces.y += umass;
            faces.z += vmom;
            faces.w += vmass;
        }
        status_log |= (uint32_t)(uint8_t)s << (8 * i);
    }
    // Broadcast back
#pragma unroll
    for (int32_t i = 3; i >= 0; --i) {
        const bool bit0 = i & 1;
        const bool bit1 = (i >> 1) & 1;
        const int8_t s  = ((status_log >> (i * 8)) & 0xFF);
        if (((bit0 != bit1) && (group != 0)) || (s < 1)) { continue; }
        const int32_t dx = (-1 + c_end * 2) * bit0 * (int32_t)(group != 2);
        const int32_t dy = (-1 + r_end * 2) * bit1 * (int32_t)(group != 1);
        const int3 dst   = neighbourHaloIndex(cell, {dx, dy}, chunk);
        if (dst.x >= 0) {
            u_face[dst.x] = faces.x;
            u_mass[dst.x] = faces.y;
        }
        if (dst.y >= 0) {
            v_face[dst.y] = faces.z;
            v_mass[dst.y] = faces.w;
        }
    }
}

constexpr int32_t GRID_BLOCKSIZE = 512;
constexpr int32_t GRID_BYTES     = 4 * FACE_GRID_SIZE * sizeof(float);
constexpr int32_t GRID_BLOCKS    = SATURATION / GRID_BLOCKSIZE;
static_assert(GRID_BYTES <= SM_BYTES / GRID_BLOCKS);
__global__ __launch_bounds__(GRID_BLOCKSIZE, GRID_BLOCKS) void impGridKernel(
    int32_t* __restrict__ chunk_pop,
    int32_t* __restrict__ migrant_pop,
    uint8_t* __restrict__ cell_type,
    bool* __restrict__ fluid_status,
    float* __restrict__ b,
    float* __restrict__ p_hat,
    float* __restrict__ u_face,
    float* __restrict__ v_face,
    const float* __restrict__ u_mass,
    const float* __restrict__ v_mass,
    const int8_t* __restrict__ chunk_status,
    // Diagnostics fields
    int32_t* __restrict__ peak_migs,
    int32_t* __restrict__ peak_residents
)
{
    constexpr int32_t CELLS_PER_THREAD = (CELL_GRID_SIZE + GRID_BLOCKSIZE - 1) / GRID_BLOCKSIZE;
    constexpr int32_t FACES_PER_THREAD = (FACE_GRID_SIZE + GRID_BLOCKSIZE - 1) / GRID_BLOCKSIZE;

    constexpr auto cellIdx = [](int32_t i, int32_t j) { return getFlatIdx<CELL_GRID_WIDTH>(i, j); };
    constexpr auto uIdx    = [](int32_t i, int32_t j) { return getFlatIdx<U_GRID_WIDTH>(i, j); };
    constexpr auto vIdx    = [](int32_t i, int32_t j) { return getFlatIdx<V_GRID_WIDTH>(i, j); };
    constexpr auto step    = [](int32_t& x, int32_t& y)
    { return indexStep2D<GRID_BLOCKSIZE, CELL_GRID_WIDTH>(x, y); };

    __shared__ float s_u_vel[FACE_GRID_SIZE];
    __shared__ float s_v_vel[FACE_GRID_SIZE];
    __shared__ float s_u_mass[FACE_GRID_SIZE];
    __shared__ float s_v_mass[FACE_GRID_SIZE];

    const int32_t tid             = threadIdx.x;
    const int2 chunk              = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num       = chunk.x + chunk.y * gridDim.x;
    const int8_t status           = chunk_status[chunk_num];
    const int32_t prev_num_points = chunk_pop[chunk_num];
    const int32_t num_migs        = migrant_pop[chunk_num];
    const bool prev_fluid         = fluid_status[chunk_num];

    if (status <= 0) {
        if (prev_fluid && (tid == 4)) { fluid_status[chunk_num] = false; }
        return;
    }
    const int32_t num_points = min(prev_num_points + num_migs, RESIDENT_CAP);
    if (tid == 0) {
        chunk_pop[chunk_num]   = num_points;
        migrant_pop[chunk_num] = 0;

        // Diagnostics
        atomicMax(&peak_migs[chunk_num], num_migs);
        atomicMax(&peak_residents[chunk_num], prev_num_points);
    }

    float umom[FACES_PER_THREAD];
    float umass[FACES_PER_THREAD];
    float vmom[FACES_PER_THREAD];
    float vmass[FACES_PER_THREAD];
#pragma unroll
    for (int32_t i = 0; i < FACES_PER_THREAD; ++i) {
        int32_t idx = tid + i * GRID_BLOCKSIZE;
        static_assert(FACES_PER_THREAD <= 8);
        if (idx >= FACE_GRID_SIZE) { continue; }
        idx      += chunk_num * FACE_GRID_SIZE;
        umom[i]   = u_face[idx];
        umass[i]  = u_mass[idx];
        vmom[i]   = v_face[idx];
        vmass[i]  = v_mass[idx];
    }
// Normalise momentum into velocity
#pragma unroll
    for (int32_t c = 0; c < FACES_PER_THREAD; ++c) {
        const int32_t cell = tid + c * GRID_BLOCKSIZE;
        if (cell >= FACE_GRID_SIZE) { break; }
        s_u_vel[cell]  = (umass[c] > FLOAT_ERROR) ? umom[c] / umass[c] : 0.f;
        s_u_mass[cell] = umass[c];
        s_v_vel[cell]  = ((vmass[c] > FLOAT_ERROR) ? (vmom[c] / vmass[c]) + GRAVITY * DT : 0.f);
        s_v_mass[cell] = vmass[c];
    }
    __syncthreads();

    // Classify cells
    const int2 world_chunk = {wrapX<IMP_X_CHUNKS>(chunk.x, c_torus), wrapY<IMP_Y_CHUNKS>(chunk.y, c_torus)};
    const uint32_t edges = (int32_t)(world_chunk.x == 0) | (int32_t)(world_chunk.x == IMP_X_CHUNKS - 1) << 1 |
                           (int32_t)(world_chunk.y == 0) << 2 |
                           (int32_t)(world_chunk.y == IMP_Y_CHUNKS - 1) << 3;
    float rho[CELLS_PER_THREAD]{}; // rho and type kept in registers as threads walk same cells every loop
    uint8_t type[CELLS_PER_THREAD]{};
    int32_t i_0 = tid % CELL_GRID_WIDTH;
    int32_t j_0 = tid / CELL_GRID_WIDTH;
    int32_t i = i_0, j = j_0;
    bool any_fluid = false;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        if ((i + 1 >= U_GRID_WIDTH) || (j + 1 >= V_GRID_HEIGHT)) {
            step(i, j);
            continue;
        }
        const float u_m_0 = s_u_mass[uIdx(i, j)];
        const float u_m_1 = s_u_mass[uIdx(i + 1, j)];
        const float v_m_0 = s_v_mass[vIdx(i, j)];
        const float v_m_1 = s_v_mass[vIdx(i, j + 1)];

        const uint32_t perimeters = (int32_t)(i < HALO) | ((int32_t)(i >= HALO + INNER_GRID_WIDTH) << 1) |
                                    ((int32_t)(j < HALO) << 2) |
                                    ((int32_t)(j >= HALO + INNER_GRID_WIDTH) << 3);
        const bool is_solid = perimeters & edges; // Classify cells adjacent to the world boundary as SOLID

        // Coarse-path neighbour classification goes here if I decide they count as SOLID.

        rho[c]               = (u_m_0 + u_m_1 + v_m_0 + v_m_1) * INV_DX * INV_DX * 0.25f;
        const bool is_fluid  = rho[c] >= FLUID_THRESH * RHO_0;
        type[c]              = is_solid ? SOLID : is_fluid ? FLUID : AIR;
        any_fluid           |= (type[c] == FLUID) && (__popc(perimeters) == 0);
        step(i, j);
    }
    any_fluid = __syncthreads_or(any_fluid);

    if (tid == 0) { fluid_status[chunk_num] = any_fluid ? 1 : 0; }
    if (!any_fluid && status < 2) { return; } // If no inner fluid cells and no points, no more work to do

    uint8_t* s_diagonal = (uint8_t*)s_v_mass; // Masses are no longer needed: recycling shared resources.

#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = tid + c * GRID_BLOCKSIZE;
        if (cell >= CELL_GRID_SIZE) { break; }
        s_diagonal[cell] = type[c];
    }
    __syncthreads();

    // Boundary conditions
    i = i_0, j = j_0;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = cellIdx(i, j);
        if (j >= CELL_GRID_WIDTH) { break; }
        const int32_t u_0 = uIdx(i, j);
        const int32_t v_0 = vIdx(i, j);

        int32_t nbr_type[4] = {1, 1, 1, 1};
        if (i > 0) { nbr_type[0] = s_diagonal[cellIdx(i - 1, j)]; }
        if (i + 1 < CELL_GRID_WIDTH) { nbr_type[1] = s_diagonal[cellIdx(i + 1, j)]; }
        if (j > 0) { nbr_type[2] = s_diagonal[cellIdx(i, j - 1)]; }
        if (j + 1 < CELL_GRID_WIDTH) { nbr_type[3] = s_diagonal[cellIdx(i, j + 1)]; }

        if (nbr_type[0] == SOLID || type[c] == SOLID) { s_u_vel[u_0] = 0.f; }
        if ((i + 1 == CELL_GRID_WIDTH) && (type[c] == SOLID)) { s_u_vel[uIdx(i + 1, j)] = 0.f; }
        if (nbr_type[2] == SOLID || type[c] == SOLID) { s_v_vel[v_0] = 0.f; }
        if ((j + 1 == CELL_GRID_WIDTH) && (type[c] == SOLID)) { s_v_vel[vIdx(i, j + 1)] = 0.f; }

        const uint8_t free_nbrs  = (uint8_t)(nbr_type[0] != SOLID) + (uint8_t)(nbr_type[1] != SOLID) +
                                   (uint8_t)(nbr_type[2] != SOLID) + (uint8_t)(nbr_type[3] != SOLID);
        type[c]                 |= free_nbrs << 4;
        cell_type[cell + chunk_num * CELL_GRID_SIZE] = type[c];
        step(i, j);
    }
    i = i_0, j = j_0;
    __syncthreads();

// Divergence
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        int32_t cell = cellIdx(i, j);
        if (cell >= CELL_GRID_SIZE) { break; }
        const float b_p = getb(i, j, rho[c], s_u_vel, s_v_vel);

        const int32_t idx = cell + chunk_num * CELL_GRID_SIZE;
        const bool fluid  = (type[c] & 0xF) == FLUID;
        if (!fluid || !prev_fluid) { p_hat[idx] = 0.f; }
        b[idx] = fluid ? b_p : 0.f;

        step(i, j);
    }
    if (status < 2) { return; }
#pragma unroll
    for (int32_t c = 0; c < FACES_PER_THREAD; ++c) {
        const int32_t cell = tid + c * GRID_BLOCKSIZE;
        const int32_t base = chunk_num * FACE_GRID_SIZE;
        if (cell >= FACE_GRID_SIZE) { continue; }
        u_face[cell + base] = s_u_vel[cell];
        v_face[cell + base] = s_v_vel[cell];
    }
}

constexpr int32_t RESTRICT_BLOCKSIZE = 256;
constexpr int32_t RESTRICT_WARPS     = RESTRICT_BLOCKSIZE >> 5;
constexpr int32_t RESTRICT_BLOCKS    = SATURATION / RESTRICT_BLOCKSIZE;
template<bool ASSEMBLE>
__global__ __launch_bounds__(RESTRICT_BLOCKSIZE, RESTRICT_BLOCKS) void coarseRestrictKernel(
    float* __restrict__ g_dgnl,
    float* __restrict__ g_rhs,
    float* __restrict__ g_sx,
    float* __restrict__ g_sy,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status,
    const uint8_t* __restrict__ cell_type,
    const float* __restrict__ p_hat,
    const float* __restrict__ b
)
{
    __shared__ int8_t s_nbr_status[9];
    __shared__ int32_t s_nbr_base[9];

    __shared__ float s_dgnl_scratch[RESTRICT_WARPS];
    __shared__ float s_r_scratch[RESTRICT_WARPS];
    __shared__ float s_sx_scratch[RESTRICT_WARPS];
    __shared__ float s_sy_scratch[RESTRICT_WARPS];

    constexpr int32_t INNER_PER_THREAD =
        (INNER_GRID_WIDTH * INNER_GRID_WIDTH + RESTRICT_BLOCKSIZE - 1) / RESTRICT_BLOCKSIZE;
    constexpr auto cellIdx = [](int32_t i, int32_t j) { return getFlatIdx<CELL_GRID_WIDTH>(i, j); };

    __shared__ uint8_t s_type[CELL_GRID_SIZE];
    __shared__ float s_press[CELL_GRID_SIZE];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t status    = chunk_status[chunk_num];
    const bool any_fluid    = fluid_status[chunk_num];
    const int32_t dst_x     = wrapX<IMP_X_CHUNKS>(chunk.x, c_torus);
    const int32_t dst_y     = wrapY<IMP_Y_CHUNKS>(chunk.y, c_torus);
    const int32_t dst_num   = dst_x + IMP_X_CHUNKS * dst_y;

    buildNbrTable(chunk, chunk_status, fluid_status, s_nbr_status, s_nbr_base);
    __syncthreads();

    if (!(any_fluid && (status >= 1))) {
        if (tid == 0) {
            g_rhs[dst_num] = 0.f;
            if constexpr (ASSEMBLE) {
                g_dgnl[dst_num] = 1.f;
                g_sx[dst_num]   = 0.f;
                g_sy[dst_num]   = 0.f;
            }
        }
        return;
    }

    gatherPressureStencil<RESTRICT_BLOCKSIZE>(p_hat, cell_type, s_nbr_status, s_nbr_base, s_type, s_press);
    __syncthreads();

    const int32_t cell_base = s_nbr_base[4];
    float r_sum = 0.f, dgnl = 0.f, sx = 0.f, sy = 0.f;
    int32_t i = tid % INNER_GRID_WIDTH;
    int32_t j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < INNER_PER_THREAD; ++c) {
        if (j >= INNER_GRID_WIDTH) { break; }
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = cellIdx(c_i, c_j);
        if (s_type[cell] == FLUID) {
            const float b_c  = b[cell_base + cell];
            r_sum           += residualAt(s_type, s_press, c_i, c_j, b_c);
            if constexpr (ASSEMBLE) { // only the first application per substep
                auto face = [&](int32_t n_i, int32_t n_j, bool crossing, bool owned_seam, float& seam)
                {
                    const uint8_t t = s_type[cellIdx(n_i, n_j)];
                    const float k   = faceCoeff(s_type, c_i, c_j, n_i, n_j);
                    if (t == AIR || (t == FLUID && crossing)) { dgnl += k; }
                    if (t == FLUID && owned_seam) { seam += k; }
                };
                face(c_i - 1, c_j, i == 0, i == 0, sx); // −x: crosses and owned
                face(c_i, c_j - 1, j == 0, j == 0, sy); // −y: crosses and owned
                face(
                    c_i,
                    c_j + 1,
                    j == INNER_GRID_WIDTH - 1,
                    false,
                    sy
                ); // +y: crosses, the neighbour owns it
                face(
                    c_i + 1,
                    c_j,
                    i == INNER_GRID_WIDTH - 1,
                    false,
                    sx
                ); // +x: crosses, the neighbour owns it
            }
        }
        indexStep2D<RESTRICT_BLOCKSIZE, INNER_GRID_WIDTH>(i, j);
    }

    // Block reduction
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        r_sum += __shfl_down_sync(0xFFFFFFFFu, r_sum, off);
        if constexpr (ASSEMBLE) {
            dgnl += __shfl_down_sync(0xFFFFFFFFu, dgnl, off);
            sx   += __shfl_down_sync(0xFFFFFFFFu, sx, off);
            sy   += __shfl_down_sync(0xFFFFFFFFu, sy, off);
        }
    }
    if (lane == 0) {
        s_r_scratch[warp] = r_sum;
        if constexpr (ASSEMBLE) {
            s_dgnl_scratch[warp] = dgnl;
            s_sx_scratch[warp]   = sx;
            s_sy_scratch[warp]   = sy;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const bool live = lane < RESTRICT_WARPS;
        r_sum           = live ? s_r_scratch[lane] : 0.f;
        if constexpr (ASSEMBLE) {
            dgnl = live ? s_dgnl_scratch[lane] : 0.f;
            sx   = live ? s_sx_scratch[lane] : 0.f;
            sy   = live ? s_sy_scratch[lane] : 0.f;
        }
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            r_sum += __shfl_down_sync(0xFFFFFFFFu, r_sum, off);
            if constexpr (ASSEMBLE) {
                dgnl += __shfl_down_sync(0xFFFFFFFFu, dgnl, off);
                sx   += __shfl_down_sync(0xFFFFFFFFu, sx, off);
                sy   += __shfl_down_sync(0xFFFFFFFFu, sy, off);
            }
        }
    }
    if (tid == 0) {
        g_rhs[dst_num] = r_sum;
        if constexpr (ASSEMBLE) {
            g_dgnl[dst_num] = dgnl;
            g_sx[dst_num]   = sx;
            g_sy[dst_num]   = sy;
        }
    }
}

static_assert(
    5 * 4 * IMP_NUM_CHUNKS <= SM_BYTES / 2,
    "Too many chunks for the coarse solve kernel to sustain in smem"
);
__global__ void coarseSolveKernel( // Any choice of blocksize less than 1024 must be greater than IMP_NUM_CHUNKS
    float* __restrict__ g_e,
    const float* __restrict__ g_dgnl,
    const float* __restrict__ g_rhs,
    const float* __restrict__ g_sx,
    const float* __restrict__ g_sy
)
{
    constexpr auto colrStep = [](int32_t& i, int32_t& j) { indexStep2D<2 * 1024, IMP_X_CHUNKS>(i, j); };

    constexpr int32_t CPT = (IMP_NUM_CHUNKS + 1024 - 1) / 1024; // Chunks per thread

    __shared__ float s_inv_dgnl[IMP_NUM_CHUNKS];
    __shared__ float s_rhs[IMP_NUM_CHUNKS];
    __shared__ float s_sx[IMP_NUM_CHUNKS];
    __shared__ float s_sy[IMP_NUM_CHUNKS];
    __shared__ float s_e[IMP_NUM_CHUNKS];

    const int32_t tid = threadIdx.x;

    float rhs[CPT]{};
    float dgnl[CPT]{};
    float sx[CPT]{};
    float sy[CPT]{};
#pragma unroll
    for (int32_t c = 0; c < CPT; ++c) {
        const int32_t chunk = tid + c * 1024;
        if (chunk >= IMP_NUM_CHUNKS) { break; }
        dgnl[c] = g_dgnl[chunk];
        rhs[c]  = g_rhs[chunk];
        sx[c]   = g_sx[chunk];
        sy[c]   = g_sy[chunk];
    }
#pragma unroll
    for (int32_t c = 0; c < CPT; ++c) {
        const int32_t chunk = tid + c * 1024;
        if (chunk >= IMP_NUM_CHUNKS) { break; }
        s_inv_dgnl[chunk] = (dgnl[c] > 0.f) ? 1.f / dgnl[c] : 0.f;
        s_rhs[chunk]      = rhs[c];
        s_sx[chunk]       = sx[c];
        s_sy[chunk]       = sy[c];
        s_e[chunk]        = 0.f;
    }
    __syncthreads();
    // Colour sweeps
    for (int32_t s = 0; s < COARSE_SWEEPS; ++s) {
#pragma unroll
        for (int32_t colr = RED; colr <= BLACK; ++colr) {
            int32_t i = (2 * tid) % IMP_X_CHUNKS;
            int32_t j = (2 * tid) / IMP_X_CHUNKS;
#pragma unroll
            for (int32_t c = 0; c < CPT; ++c) {
                constexpr auto parity = [](int32_t i, int32_t j) { return (i + j) & 1; };
                const int32_t par     = parity(i, j);
                int32_t c_i           = i + ((colr == RED) ? 1 - par : par);
                int32_t c_j           = j;
                if (c_i == IMP_X_CHUNKS) {
                    c_i = 0;
                    ++c_j;
                }
                if (c_j >= IMP_Y_CHUNKS) { break; }
                const int32_t chunk  = c_i + c_j * IMP_X_CHUNKS;
                float e              = s_e[chunk];
                const float inv_dgnl = s_inv_dgnl[chunk];
                const float x_self   = (c_i > 0) ? s_sx[chunk] * s_e[chunk - 1] : 0.f;
                const float x_nbr    = (c_i < IMP_X_CHUNKS - 1) ? s_sx[chunk + 1] * s_e[chunk + 1] : 0.f;
                const float y_self   = (c_j > 0) ? s_sy[chunk] * s_e[chunk - IMP_X_CHUNKS] : 0.f;
                const float y_nbr =
                    (c_j < IMP_Y_CHUNKS - 1) ? s_sy[chunk + IMP_X_CHUNKS] * s_e[chunk + IMP_X_CHUNKS] : 0.f;
                const float sum  = x_self + x_nbr + y_self + y_nbr + s_rhs[chunk];
                s_e[chunk]      += COARSE_OMEGA * fmaf(sum, inv_dgnl, -e);
                colrStep(i, j);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int32_t c = 0; c < CPT; ++c) {
        const int32_t chunk = tid + c * 1024;
        if (chunk >= IMP_NUM_CHUNKS) { break; }
        g_e[chunk] = s_e[chunk];
    }
}

constexpr int32_t CORR_BLOCKSIZE = 128;
constexpr int32_t CORR_BLOCKS    = SATURATION / CORR_BLOCKSIZE;
__global__ __launch_bounds__(CORR_BLOCKSIZE, CORR_BLOCKS) void coarseCorrectKernel(
    float* __restrict__ p_hat,
    const float* __restrict__ g_e,
    const uint8_t* __restrict__ cell_type
)
{
    constexpr int32_t CELLS_PER_THREAD = (INNER_GRID_SIZE + CORR_BLOCKSIZE - 1) / CORR_BLOCKSIZE;

    const int32_t tid               = threadIdx.x;
    const int32_t storage_chunk_num = blockIdx.x + blockIdx.y * IMP_X_CHUNKS;
    const int32_t base              = storage_chunk_num * CELL_GRID_SIZE;
    const int32_t scene_chunk_num =
        wrapX<IMP_X_CHUNKS>(blockIdx.x, c_torus) + wrapY<IMP_Y_CHUNKS>(blockIdx.y, c_torus) * IMP_X_CHUNKS;

    const float e = g_e[scene_chunk_num];
    if (e == 0.f) { return; }

    uint32_t type[CELLS_PER_THREAD]{};
    int32_t i = tid % INNER_GRID_WIDTH;
    int32_t j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = c_i + c_j * CELL_GRID_WIDTH;
        if (j >= INNER_GRID_WIDTH) { break; }
        type[c] = (uint32_t)cell_type[base + cell];
        indexStep2D<CORR_BLOCKSIZE, INNER_GRID_WIDTH>(i, j);
    }
    i = tid % INNER_GRID_WIDTH;
    j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = c_i + c_j * CELL_GRID_WIDTH;
        if (j < INNER_GRID_WIDTH && (type[c] & 0xF) == FLUID) {
            atomicAdd(&p_hat[base + cell], e); // Guarantees fire-and-forget on sm_61
        }
        indexStep2D<CORR_BLOCKSIZE, INNER_GRID_WIDTH>(i, j);
    }
}

constexpr int32_t ITER_BLOCKSIZE   = 256;
constexpr int32_t CELLS_PER_COLOUR = (CELL_GRID_SIZE + 1) / 2;
constexpr int32_t ITER_BYTES =
    CELLS_PER_COLOUR * (4 * sizeof(float) + 2 * sizeof(uint8_t)) + 9 * (sizeof(int8_t) + sizeof(int32_t));
constexpr int32_t ITER_BLOCKS = SATURATION / ITER_BLOCKSIZE;
static_assert(
    ITER_BYTES <= SM_BYTES / ITER_BLOCKS,
    "iterKernel: smem demand is too high to achieve saturation"
);
__global__ __launch_bounds__(ITER_BLOCKSIZE, ITER_BLOCKS) void iterKernel(
        float* __restrict__ p_hat_dst,
        const float* __restrict__ p_hat_src,
        const float* __restrict__ b,
        const uint8_t* __restrict__ cell_type,
        const int8_t* __restrict__ chunk_status,
        const bool* __restrict__ fluid_status
    )
{
    constexpr int32_t CELLS_PER_THREAD = (CELL_GRID_SIZE + ITER_BLOCKSIZE - 1) / ITER_BLOCKSIZE;

    constexpr auto fullStep = [](int32_t& i, int32_t& j)
    { indexStep2D<ITER_BLOCKSIZE, CELL_GRID_WIDTH>(i, j); };
    constexpr auto inStepDouble = [](int32_t& i, int32_t& j)
    { indexStep2D<2 * ITER_BLOCKSIZE, INNER_GRID_WIDTH>(i, j); };
    constexpr auto inStepSingle = [](int32_t& i, int32_t& j)
    { indexStep2D<ITER_BLOCKSIZE, INNER_GRID_WIDTH>(i, j); };
    constexpr auto parity = [](int32_t i, int32_t j) { return (i + j) & 1; };

    __shared__ int8_t s_nbr_status[9];
    __shared__ int32_t s_nbr_base[9];

    __shared__ uint8_t s_red_diag[CELLS_PER_COLOUR];
    __shared__ float s_red_press[CELLS_PER_COLOUR];
    __shared__ float s_red_wb[CELLS_PER_COLOUR];

    __shared__ uint8_t s_black_diag[CELLS_PER_COLOUR];
    __shared__ float s_black_press[CELLS_PER_COLOUR];
    __shared__ float s_black_wb[CELLS_PER_COLOUR];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t my_base   = chunk_num * CELL_GRID_SIZE;
    const bool any_fluid    = fluid_status[chunk_num];

    if (tid < 9) {
        const int32_t dx      = (tid % 3) - 1;
        const int32_t dy      = (tid / 3) - 1;
        const int2 dst        = getChunkNbr(chunk, {dx, dy});
        const int32_t dst_num = dst.x + dst.y * IMP_X_CHUNKS;
        if (dst.x >= 0) {
            const int32_t s   = chunk_status[dst_num];
            const bool f      = fluid_status[dst_num];
            s_nbr_status[tid] = ((tid == 4) || (s == -1)) ? s : s * f;
            s_nbr_base[tid]   = dst_num * CELL_GRID_SIZE;
        } else {
            s_nbr_status[tid] = -1;
            s_nbr_base[tid]   = -1;
        }
    }
    __syncthreads();

    const int32_t status = s_nbr_status[4];
    if ((status < 1) || ((status == 1) && !any_fluid)) { return; }

    // Gather cell values in bulk
    float my_press[CELLS_PER_THREAD]{};
    float my_b[CELLS_PER_THREAD]{};
    uint8_t my_type[CELLS_PER_THREAD]{};

    int32_t i = tid % CELL_GRID_WIDTH;
    int32_t j = tid / CELL_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        if (j >= CELL_GRID_WIDTH) { break; }
        const bool i_bound  = i < HALO || i >= HALO + INNER_GRID_WIDTH;
        const bool j_bound  = j < HALO || j >= HALO + INNER_GRID_WIDTH;
        const int32_t i_nbr = !i_bound ? 0 : (i < HALO) ? -1 : 1;
        const int32_t j_nbr = !j_bound ? 0 : (j < HALO) ? -1 : 1;
        const int32_t idx   = (i_nbr + 1) + (j_nbr + 1) * 3;
        const int8_t stat   = s_nbr_status[idx];
        const int32_t base  = s_nbr_base[idx];

        if ((stat > 0) && (i_nbr * j_nbr == 0)) { // Exclude halo corner cells and cells from OOB neighbours
            const int32_t cell =
                (i - INNER_GRID_WIDTH * i_nbr) + (j - INNER_GRID_WIDTH * j_nbr) * CELL_GRID_WIDTH;

            my_press[c] = p_hat_src[cell + base];
            if (!(i_bound || j_bound)) { // Only gather b and cell_type for my chunk's inner cells
                my_b[c]    = b[cell + base];
                my_type[c] = cell_type[cell + base];
            }
        }
        fullStep(i, j);
    }
    // Split into colour groups
    i = tid % CELL_GRID_WIDTH;
    j = tid / CELL_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = i + j * CELL_GRID_WIDTH;
        if (cell >= CELL_GRID_SIZE) { break; }

        uint8_t diagonal = ((my_type[c] & 0xF) == FLUID) ? (my_type[c] >> 4) : 0u;
        float inv_diag   = getInvDiag(diagonal);
        float w          = OMEGA * inv_diag;

        const bool i_bound = i < HALO || i >= HALO + INNER_GRID_WIDTH;
        const bool j_bound = j < HALO || j >= HALO + INNER_GRID_WIDTH;
        const bool halo    = j_bound || i_bound;
        my_press[c]        = (w > 0.f || halo) ? my_press[c] : 0.f;

        const int32_t par = parity(i, j);
        if (par == RED) {
            s_red_press[cell >> 1] = my_press[c];
            s_red_diag[cell >> 1]  = diagonal;
            s_red_wb[cell >> 1]    = w * my_b[c];
        } else {
            s_black_press[cell >> 1] = my_press[c];
            s_black_diag[cell >> 1]  = diagonal;
            s_black_wb[cell >> 1]    = w * my_b[c];
        }
        fullStep(i, j);
    }
    __syncthreads();

    constexpr int32_t half_cells = (INNER_GRID_SIZE + 2 * ITER_BLOCKSIZE - 1) / (2 * ITER_BLOCKSIZE);
    // Gauss-Seidel
    i = (2 * tid) % INNER_GRID_WIDTH;
    j = (2 * tid) / INNER_GRID_WIDTH;
    for (int32_t k = 0; k < INNER_ITERS; ++k) {
#pragma unroll
        for (int32_t colr = RED; colr <= BLACK; ++colr) {
#pragma unroll
            for (int32_t c = 0; c < half_cells; ++c) {
                const int32_t par = parity(i, j);
                int32_t colr_i    = i + HALO + (colr ? 1 - par : par);
                int32_t colr_j    = j + HALO;
                if (colr_i == INNER_GRID_WIDTH + HALO) {
                    colr_i = HALO;
                    ++colr_j;
                }
                if (colr_j >= INNER_GRID_WIDTH + HALO) { break; }

                if (colr == RED) { // Block-uniform decision
                    gaussSeidelPass(s_red_press, s_red_diag, s_red_wb, s_black_press, colr_i, colr_j);
                } else {
                    gaussSeidelPass(s_black_press, s_black_diag, s_black_wb, s_red_press, colr_i, colr_j);
                }
                inStepDouble(i, j);
            }
            i = (2 * tid) % INNER_GRID_WIDTH;
            j = (2 * tid) / INNER_GRID_WIDTH;
            __syncthreads();
        }
    }
    // Writeback
    i = tid % INNER_GRID_WIDTH;
    j = tid / INNER_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        if (j >= INNER_GRID_WIDTH) { break; }
        const int32_t c_i = i + HALO, c_j = j + HALO;
        const int32_t cell = c_i + c_j * CELL_GRID_WIDTH;
        const int32_t par  = parity(c_i, c_j);
        float pressure;
        if (par == RED) {
            pressure = s_red_press[cell >> 1];
        } else {
            pressure = s_black_press[cell >> 1];
        }
        if constexpr (PROJECTED) {
            p_hat_dst[cell + my_base] = fmaxf(pressure, MIN_PRESSURE);
        } else {
            p_hat_dst[cell + my_base] = pressure;
        }
        inStepSingle(i, j);
    }
}

constexpr int32_t PROJ_BLOCKSIZE = 256;
constexpr int32_t X_GRID_W       = (CELL_GRID_WIDTH + 2);
constexpr int32_t X_GRID_SIZE    = X_GRID_W * X_GRID_W;
constexpr int32_t PROJ_BYTES =
    X_GRID_SIZE * (sizeof(float) + sizeof(uint8_t)) + 9 * (sizeof(int8_t) + sizeof(int32_t));
constexpr int32_t PROJ_BLOCKS = SATURATION / PROJ_BLOCKSIZE;
static_assert(PROJ_BYTES <= SM_BYTES / PROJ_BLOCKS);
__global__ __launch_bounds__(PROJ_BLOCKSIZE, PROJ_BLOCKS) void projectionKernel(
        float* __restrict__ u_face,
        float* __restrict__ v_face,
        const float* __restrict__ p_hat,
        const uint8_t* __restrict__ cell_type,
        const int8_t* __restrict__ chunk_status,
        const bool* __restrict__ fluid_status
    )
{
    constexpr int32_t CELLS_PER_THREAD = (X_GRID_SIZE + PROJ_BLOCKSIZE - 1) / PROJ_BLOCKSIZE;
    constexpr int32_t FACES_PER_THREAD = (FACE_GRID_SIZE + PROJ_BLOCKSIZE - 1) / PROJ_BLOCKSIZE;

    constexpr auto faceStep = [](int32_t& i, int32_t& j) { indexStep2D<PROJ_BLOCKSIZE, U_GRID_WIDTH>(i, j); };
    constexpr auto xStep    = [](int32_t& i, int32_t& j) { indexStep2D<PROJ_BLOCKSIZE, X_GRID_W>(i, j); };
    constexpr auto uFaceIdx = [](int32_t i, int32_t j) { return getFlatIdx<U_GRID_WIDTH>(i, j); };
    constexpr auto vFaceIdx = [](int32_t i, int32_t j) { return getFlatIdx<V_GRID_WIDTH>(i, j); };
    constexpr auto cellIdx  = [](int32_t i, int32_t j) { return getFlatIdx<X_GRID_W>(i, j); };

    __shared__ uint8_t s_type[X_GRID_SIZE];
    __shared__ float s_press[X_GRID_SIZE];

    __shared__ int8_t s_nbr_status[9];
    __shared__ int32_t s_nbr_base[9];

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t my_base   = chunk_num * FACE_GRID_SIZE;
    const int32_t status    = chunk_status[chunk_num];

    if (tid < 9) {
        const int32_t dx      = (tid % 3) - 1;
        const int32_t dy      = (tid / 3) - 1;
        const int2 dst        = getChunkNbr(chunk, {dx, dy});
        const int32_t dst_num = dst.x + dst.y * IMP_X_CHUNKS;
        if (dst.x >= 0) {
            const int32_t s   = chunk_status[dst_num];
            const bool f      = fluid_status[dst_num];
            s_nbr_status[tid] = ((tid == 4) || (s == -1)) ? s : s * f;
            s_nbr_base[tid]   = dst_num * CELL_GRID_SIZE;
        } else {
            s_nbr_status[tid] = -1;
            s_nbr_base[tid]   = -1;
        }
    }
    __syncthreads();
    if (status < 2) { return; }

    // Gather extended grid cell values in bulk
    float r_press[CELLS_PER_THREAD]{};
    uint8_t r_type[CELLS_PER_THREAD]{};

    int32_t i = tid % X_GRID_W;
    int32_t j = tid / X_GRID_W;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        if (j >= X_GRID_W) { break; }
        const bool i_bound  = i < HALO + 1 || i >= HALO + 1 + INNER_GRID_WIDTH;
        const bool j_bound  = j < HALO + 1 || j >= HALO + 1 + INNER_GRID_WIDTH;
        const int32_t i_nbr = !i_bound ? 0 : (i < HALO + 1) ? -1 : 1;
        const int32_t j_nbr = !j_bound ? 0 : (j < HALO + 1) ? -1 : 1;
        const int32_t idx   = (i_nbr + 1) + (j_nbr + 1) * 3;
        const int8_t stat   = s_nbr_status[idx];
        const int32_t base  = s_nbr_base[idx];

        if (stat != -1) {
            const int32_t cell =
                (i - 1 - INNER_GRID_WIDTH * i_nbr) + (j - 1 - INNER_GRID_WIDTH * j_nbr) * CELL_GRID_WIDTH;
            const bool active = stat > 0;
            r_press[c]        = active ? p_hat[cell + base] : 0;
            r_type[c]         = active ? cell_type[cell + base] : 2;
        } else { // OOB neighbours are left unset: default to 0 pressure and solid cell type
            r_press[c] = 0.f;
            r_type[c]  = 0u;
        }
        xStep(i, j);
    }
    // Store in shared memory
    i = tid % X_GRID_W;
    j = tid / X_GRID_W;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = i + j * X_GRID_W;
        if (cell >= X_GRID_SIZE) { break; }

        s_press[cell] = r_press[c];
        s_type[cell]  = r_type[c] & 0xF;
        xStep(i, j);
    }
    __syncthreads();

    // Project pressure onto the faces
    i = tid % U_GRID_WIDTH;
    j = tid / U_GRID_WIDTH;
    for (int32_t c = 0; c < FACES_PER_THREAD; ++c) {
        struct CellData
        {
            float press;
            uint8_t type;
        };
        if (j >= V_GRID_HEIGHT) { break; }

        int32_t cell        = cellIdx(i, j + 1);
        const CellData left = {s_press[cell], s_type[cell]};
        ++cell;
        const CellData self  = {s_press[cell], s_type[cell]};
        cell                -= X_GRID_W;
        const CellData up    = {s_press[cell], s_type[cell]};

        if (j < U_GRID_HEIGHT) {
            const float u_proj  = (self.press - left.press) * INV_DX;
            const int32_t u_idx = uFaceIdx(i, j);
            if (self.type != SOLID && left.type != SOLID) {
                u_face[u_idx + my_base] -= u_proj;
            } else {
                u_face[u_idx + my_base] = 0.f;
            }
        }
        if (i < V_GRID_WIDTH) {
            const float v_proj  = (self.press - up.press) * INV_DX;
            const int32_t v_idx = vFaceIdx(i, j);
            if (self.type != SOLID && up.type != SOLID) {
                v_face[v_idx + my_base] -= v_proj;
            } else {
                v_face[v_idx + my_base] = 0;
            }
        }
        faceStep(i, j);
    }
}

constexpr int32_t G2P_BLOCKSIZE = 256;
constexpr int32_t MPT           = (MIGRANT_CAP + G2P_BLOCKSIZE - 1) / G2P_BLOCKSIZE; // Migrants per thread
constexpr int32_t G2P_BYTES =
    2 * FACE_GRID_SIZE * sizeof(float) + MIGRANT_CAP * sizeof(int16_t) + 9 * sizeof(int32_t);
constexpr int32_t G2P_BLOCKS = SATURATION / G2P_BLOCKSIZE;
static_assert(G2P_BYTES <= SM_BYTES / G2P_BLOCKS);
__global__ __launch_bounds__(G2P_BLOCKSIZE, G2P_BLOCKS) void impG2PKernel(
        int32_t* __restrict__ chunk_pop,
        int32_t* __restrict__ migrant_pop,
        float* __restrict__ pos_x,
        float* __restrict__ pos_y,
        float* __restrict__ vel_x,
        float* __restrict__ vel_y,
        float* __restrict__ C_11,
        float* __restrict__ C_12,
        float* __restrict__ C_21,
        float* __restrict__ C_22,
        const float* __restrict__ u_face,
        const float* __restrict__ v_face,
        const int8_t* __restrict__ chunk_status,
        // Diagnostics fields
        int32_t* __restrict__ clamped_vel,
        int32_t* __restrict__ clamped_pos
    )
{
    constexpr int32_t FACES_PER_THREAD  = (FACE_GRID_SIZE + G2P_BLOCKSIZE - 1) / G2P_BLOCKSIZE;
    constexpr int32_t POINTS_PER_THREAD = (RESIDENT_CAP + G2P_BLOCKSIZE - 1) / G2P_BLOCKSIZE;

    __shared__ float s_u_face[FACE_GRID_SIZE];
    __shared__ float s_v_face[FACE_GRID_SIZE];
    __shared__ int16_t s_mig_list[MIGRANT_CAP];
    static_assert(RESIDENT_CAP <= 1 << 15);
    __shared__ int32_t s_mig_count[9];

    const int32_t tid        = threadIdx.x;
    const int2 chunk         = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num  = chunk.x + chunk.y * gridDim.x;
    const int32_t num_points = chunk_pop[chunk_num];
    const int8_t status      = chunk_status[chunk_num];

    if (tid < 9) { s_mig_count[tid] = 0; }
    __syncthreads();
    if (status != 2) { return; }

    // Load face data
    float u[FACES_PER_THREAD]{};
    float v[FACES_PER_THREAD]{};
    const int32_t face_base = chunk_num * FACE_GRID_SIZE;
#pragma unroll
    for (int32_t i = 0; i < FACES_PER_THREAD; ++i) {
        const int32_t face = tid + i * G2P_BLOCKSIZE;
        if (face < FACE_GRID_SIZE) {
            u[i] = u_face[face_base + face];
            v[i] = v_face[face_base + face];
        }
    }
    // Load initial particle
    float pos[2]{0};
    const int32_t point_base = chunk_num * IMP_CHUNK_CAP;
    if (tid < num_points) {
        pos[0] = pos_x[tid + point_base];
        pos[1] = pos_y[tid + point_base];
    }
#pragma unroll
    for (int32_t i = 0; i < FACES_PER_THREAD; ++i) {
        const int32_t face = tid + i * G2P_BLOCKSIZE;
        if (face < MIGRANT_CAP) {
            static_assert(MIGRANT_CAP <= FACE_GRID_SIZE);
            s_mig_list[face] = -1; // Sentinel preset
        }
        if (face < FACE_GRID_SIZE) {
            s_u_face[face] = u[i];
            s_v_face[face] = v[i];
        }
    }
    __syncthreads();

    // Grid to particle phase:
    for (int32_t p = 0; p < POINTS_PER_THREAD; ++p) {
        const int32_t point = tid + p * G2P_BLOCKSIZE;
        const int32_t idx   = point + point_base;
        const bool live     = point < num_points;
        bool v_clamped      = false;
        if (live) {
            v_clamped = G2P(idx, pos, vel_x, vel_y, C_11, C_12, C_21, C_22, s_u_face, s_v_face);
        } else if (p * G2P_BLOCKSIZE >= num_points) {
            break;
        }
        // Check if particle is migrating
        int32_t x_zone = 1;
        int32_t y_zone = 1;
        if (live) {
            x_zone = (pos[0] < 0.f) ? 0 : (pos[0] < (float)INNER_GRID_WIDTH * DX) ? 1 : 2;
            y_zone = (pos[1] < 0.f) ? 0 : (pos[1] < (float)INNER_GRID_WIDTH * DX) ? 1 : 2;
        }
        if ((x_zone != 1 || y_zone != 1)) {
            // Coordinate shift to destination system
            const float dx = (float)(x_zone - 1) * DX * INNER_GRID_WIDTH * -1.f;
            const float dy = (float)(y_zone - 1) * DX * INNER_GRID_WIDTH * -1.f;
            pos[0]         = fminf(dx + pos[0], CHUNK_UB);
            pos[1]         = fminf(dy + pos[1], CHUNK_UB);
        }
        if (live) {
            pos_x[idx] = pos[0];
            pos_y[idx] = pos[1];
        }
        // Start loading the next point
        if (point + G2P_BLOCKSIZE < num_points) {
            pos[0] = pos_x[idx + G2P_BLOCKSIZE];
            pos[1] = pos_y[idx + G2P_BLOCKSIZE];
        }
        // Assign destination slots for migrants while next the next point loads
        int32_t p_clamped = 0;
        logMigrants(point, s_mig_count, s_mig_list, x_zone, y_zone, &pos_x[idx], &pos_y[idx], p_clamped);

        // Diagnostics
        const Bitmask v_clamped_lanes = __ballot_sync(0xFFFFFFFF, v_clamped);
        const Bitmask u_wall_lanes    = __ballot_sync(0xFFFFFFFF, p_clamped & 1);
        const Bitmask v_wall_lanes    = __ballot_sync(0xFFFFFFFF, p_clamped & 2);
        if ((tid & 31) == 0) {
            atomicAdd(&clamped_vel[chunk_num], __popc(v_clamped_lanes));
            atomicAdd(&clamped_pos[chunk_num], __popc(u_wall_lanes));
            atomicAdd(&clamped_pos[chunk_num + IMP_NUM_CHUNKS], __popc(v_wall_lanes));
        }
    }
    __syncthreads();

    // ===== Migration phase ===========================

    // Shared memory init
    int32_t* s_mig_total = &s_mig_count[4]; // Slot 4 unused as it corresponds to the origin chunk.
    // Face grid no longer needed: smem recycled.
    Bitmask* s_tail_mask = (Bitmask*)s_u_face;           // Bitmask of migrants in the tail region
    int32_t* s_hole_ctr  = (int32_t*)(s_tail_mask + 32); // Used to map migrants to remainers densely
    int32_t* s_nbr_off = (int32_t*)(s_hole_ctr + 1); // Migrants from other chunks already at our destinations
    int16_t* s_rem_list = (int16_t*)(s_nbr_off + 9); // Dense list of tail remainers
    int16_t* s_hole     = (int16_t*)(s_rem_list + MIGRANT_CAP); // Maps non-tail migrants to tail remainers

    constexpr size_t migration_bytes =
        32u * sizeof(Bitmask) + (9u + 1u) * sizeof(int32_t) + (1u + 1u) * MIGRANT_CAP * sizeof(int16_t);
    static_assert(migration_bytes < FACE_GRID_SIZE * sizeof(float), "New data must fit in recycled smem");

    constexpr int32_t num_masks = ((MIGRANT_CAP + 31) >> 5);
    static_assert(
        num_masks <= 32,
        "The set of bitmasks that span the compaction tail must fit within a warp at 1 bitmask per "
        "thread."
    );

    constexpr int32_t BPT = (num_masks + G2P_BLOCKSIZE - 1) / G2P_BLOCKSIZE; // Bitmasks per thread
    for (int32_t i = 0; i < BPT; ++i) {
        const int32_t mask = tid + i * G2P_BLOCKSIZE;
        if (mask < num_masks) { s_tail_mask[mask] = 0u; }
    }

    if (tid == 0) { *s_hole_ctr = 0; }
    const int32_t warp = tid >> 5;
    static_assert(
        G2P_BLOCKSIZE >= 256,
        "Outbound migration system is calibrated for 8 or more warps per block"
    );

    // Retrieve migrant destination indices and compute total outgoing migrants
    const int32_t lane = tid & 31;
    int32_t nbr_offset = 0;
    if ((lane == 0) && (warp < 8)) {
        const int32_t zone       = warp + (warp >= 4);
        const int32_t zone_count = s_mig_count[zone];
        const int32_t dx         = (zone % 3) - 1;
        const int32_t dy         = (zone / 3) - 1;
        const int2 nbr_chunk     = getChunkNbr(chunk, {dx, dy});
        const int32_t nbr_idx    = nbr_chunk.x + nbr_chunk.y * IMP_X_CHUNKS;
        if (nbr_chunk.x > -1) { nbr_offset = atomicAdd(&migrant_pop[nbr_idx], zone_count); }
        atomicAdd(s_mig_total, zone_count);
    }
    __syncthreads();
    const int32_t tot = *s_mig_total;

    generateTailBitmask(s_tail_mask, s_hole_ctr, s_hole, num_points, tot, s_mig_list);

    if (tid == 0) { atomicAdd(&chunk_pop[chunk_num], -tot); }
    __syncthreads();

    const Bitmask tail_mask = s_tail_mask[lane];
    const int32_t pref      = tailPrefSum(tail_mask);

    matchHolesToRemainers(s_rem_list, tail_mask, pref, tot, num_points);

    if ((lane == 0) && (warp < 8)) { s_nbr_off[warp + (warp >= 4)] = nbr_offset; }
    __syncthreads();

    // Dispatch migrants
#pragma unroll
    for (int32_t m = 0; m < MPT; ++m) {
        const int32_t mig = tid + m * G2P_BLOCKSIZE;
        if (mig >= MIGRANT_CAP) { break; }
        int32_t migrant = s_mig_list[mig];
        if (migrant == -1) { continue; }
        const int32_t chunk_base = (chunk.x + chunk.y * IMP_X_CHUNKS) * IMP_CHUNK_CAP;
        const int32_t src_idx    = migrant + chunk_base;

        const bool cardinal = mig < 4 * MPC * INNER_GRID_WIDTH;
        const int32_t dir =
            cardinal ? mig / (MPC * INNER_GRID_WIDTH) : (mig - MPC * INNER_GRID_WIDTH * 4) / MPC;
        const int32_t zone       = cardinal ? 2 * dir + 1 : 2 * (dir + (dir > 1));
        const int32_t dx         = (zone % 3) - 1;
        const int32_t dy         = (zone / 3) - 1;
        const int2 nbr_chunk     = getChunkNbr(chunk, {dx, dy});
        const int32_t nbr_idx    = nbr_chunk.x + nbr_chunk.y * IMP_X_CHUNKS;
        const int32_t nbr_base   = (nbr_idx + 1) * IMP_CHUNK_CAP - MIGRANT_CAP;
        const int32_t zone_base  = cardinal ? ((zone - 1) >> 1) * MPC * INNER_GRID_WIDTH :
                                              4 * MPC * INNER_GRID_WIDTH + ((zone >> 1u) - (zone > 4)) * MPC;
        const int32_t slot       = mig - zone_base;
        const int32_t nbr_offset = s_nbr_off[zone];
        const int32_t dst_idx    = nbr_base + nbr_offset + slot;

        movePoint(pos_x, pos_y, vel_x, vel_y, C_11, C_12, C_21, C_22, src_idx, dst_idx);
    }
    // Fill holes
#pragma unroll
    for (int32_t m = 0; m < MPT; ++m) {
        const int32_t mig = tid + m * G2P_BLOCKSIZE;
        if (mig >= MIGRANT_CAP) { break; }
        int32_t migrant = s_mig_list[mig];
        if (migrant == -1) { continue; }
        const int32_t chunk_base = (chunk.x + chunk.y * IMP_X_CHUNKS) * IMP_CHUNK_CAP;
        const int32_t dst_idx    = migrant + chunk_base;
        const int32_t hole       = s_hole[mig];
        if (hole == -1) { continue; }

        const int32_t rem     = s_rem_list[hole];
        const int32_t src_idx = rem + chunk_base;

        movePoint(pos_x, pos_y, vel_x, vel_y, C_11, C_12, C_21, C_22, src_idx, dst_idx);
    }
}

constexpr int32_t OUT_BLOCKSIZE = 256;
constexpr int32_t OUT_BYTES     = 0;
constexpr int32_t OUT_BLOCKS    = SATURATION / OUT_BLOCKSIZE;
static_assert(OUT_BYTES <= SM_BYTES / OUT_BLOCKS);
__global__ void __launch_bounds__(OUT_BLOCKSIZE, OUT_BLOCKS) impOutputKernel(
        const int8_t* __restrict__ chunk_status,
        const float* __restrict__ pos_x,
        const float* __restrict__ pos_y,
        const float* __restrict__ vel_x,
        const float* __restrict__ vel_y,
        const int32_t* __restrict__ chunk_pop,
        const int32_t* __restrict__ migrant_pop,
        // Diagnostics
        int32_t* __restrict__ diag_status,
        int32_t* __restrict__ diag_pop
    )
{
    constexpr int32_t POINTS_PER_THREAD = (RESIDENT_CAP + OUT_BLOCKSIZE - 1) / OUT_BLOCKSIZE;

    const int32_t tid      = threadIdx.x;
    const int2 scene_chunk = {
        wrapX<IMP_X_CHUNKS>(blockIdx.x, c_torus),
        wrapY<IMP_Y_CHUNKS>(blockIdx.y, c_torus)
    };
    const int32_t chunk_num  = scene_chunk.x + scene_chunk.y * IMP_X_CHUNKS;
    const int32_t num_points = chunk_pop[chunk_num];
    const int32_t num_migs   = migrant_pop[chunk_num];
    const int8_t status      = chunk_status[chunk_num];
    const int32_t count      = min(num_points + num_migs, RESIDENT_CAP);

    if (tid == 0) {
        c_output.chunk_pop[chunk_num] = count;
        diag_pop[chunk_num]           = count;
        diag_status[chunk_num]        = (int32_t)status;
    }

    // Submit particles
    if (count == 0) { return; }
    const int32_t base = chunk_num * IMP_CHUNK_CAP;
#pragma unroll 2
    for (int32_t p = 0; p < POINTS_PER_THREAD; ++p) {
        const int32_t point = tid + p * OUT_BLOCKSIZE;
        const int32_t mig   = point - num_points;
        const bool mig_pool = mig >= 0;
        if (point >= count) { break; }

        const int32_t idx      = base + (mig_pool ? mig + RESIDENT_CAP : point);
        float2 pos             = {pos_x[idx], pos_y[idx]};
        const float2 vel       = {vel_x[idx], vel_y[idx]};
        pos.x                 += (float)scene_chunk.x * DX * INNER_GRID_WIDTH;
        pos.y                 += (float)scene_chunk.y * DX * INNER_GRID_WIDTH;
        const int32_t dst_idx  = point + chunk_num * RESIDENT_CAP;
        c_output.pos[dst_idx]  = pos;
        c_output.vel[dst_idx]  = vel;
    }
}

#include "diagnostics.cuh"
#include "impMPM-auxiliary.cuh"
#include "impMPM-helpers.cuh"
