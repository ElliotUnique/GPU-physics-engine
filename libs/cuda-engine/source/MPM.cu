// CUDA libs
#include <vector_types.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/MPM-internal.cuh"
#include "cuda-engine/cuda-engine.h"
#include "cuda-engine/cuda-internal.cuh"

namespace eng
{
// ===== Device global variables ===========================================

// Location of the tick output targets, modified by the host each tick to point to the next output
// destination.
__constant__ View c_output;

__constant__ int2 c_torus; // Unused for MPM

// ===== TickStaging =======================================================

__host__ void MPMTickStaging::init(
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

__host__ void MPMTickStaging::outputTargetUpload(cudaStream_t stream)
{
    CUDACHECK(
        cudaMemcpyToSymbolAsync(c_output, &staged->target, sizeof(View), 0, cudaMemcpyHostToDevice, stream)
    );
}

__host__ void MPMTickStaging::torusUpload(cudaStream_t stream)
{
    CUDACHECK(
        cudaMemcpyToSymbolAsync(c_torus, &staged->torus, sizeof(int2), 0, cudaMemcpyHostToDevice, stream)
    );
}

__global__ void resetGridKernel(float4* grid)
{
    int32_t tid          = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;
    for (int32_t i = tid; i < MPM_GRID_X * MPM_GRID_Y; i += stride) { grid[i] = {0.f, 0.f, 0.f, 0.f}; }
}

__global__ void P2GKernel(
    float4* grid,
    const float2* pos,
    const float2* vel,
    const float4* C,
    const float* J,
    int32_t* num_points
)
{
    int32_t tid          = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;
    for (int32_t i = tid; i < *num_points; i += stride) {
        const float4 C_p = C[i];
        const float J_p  = J[i];

        const float p_hat    = STIFFNESS * (powf(1.f / J_p, GAMMA) - 1.f);
        const float pressure = fminf(fmaxf(p_hat, MIN_PRESS), MAX_PRESS);
        const float trace    = C_p.x + C_p.w; // divergence
        const float shear    = SHEAR_VISC * (C_p.y + C_p.z);
        const float4 sigma   = {
            -pressure + 2.f * SHEAR_VISC * C_p.x + BULK_VISC * trace,
            shear,
            shear,
            -pressure + 2.f * SHEAR_VISC * C_p.w + BULK_VISC * trace
        };
        const float V_p   = REST_VOL * J_p;
        const float coeff = -DT * V_p * 4 * INV_DX * INV_DX;
        const float4 Q    = {
            MASS * C_p.x + coeff * sigma.x,
            MASS * C_p.y + coeff * sigma.y,
            MASS * C_p.z + coeff * sigma.z,
            MASS * C_p.w + coeff * sigma.w
        };
        particleToGrid(pos[i], vel[i], Q, grid);
    }
}
__device__ inline float gridCoord(float x) { return x * INV_DX + (float)MPM_HALO; }
__device__ void particleToGrid(
    const float2 pos,
    const float2 vel,
    const float4 Q,
    float4* grid
)
{
    const float px   = pos.x;
    const float gx   = gridCoord(px);
    const int32_t bx = (int32_t)floorf(gx - 0.5f);
    const float fx   = gx - (float)bx;

    float wx[3];
    wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
    wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
    wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);

    const float py   = pos.y;
    const float gy   = gridCoord(py);
    const int32_t by = (int32_t)floorf(gy - 0.5f);
    const float fy   = gy - (float)by;

    float wy[3];
    wy[0] = 0.5f * (1.5f - fy) * (1.5f - fy);
    wy[1] = 0.75f - (fy - 1.0f) * (fy - 1.0f);
    wy[2] = 0.5f * (fy - 0.5f) * (fy - 0.5f);

#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float w     = wx[i] * wy[j];
            const float2 dpos = {
                ((float)i - fx) * DX,
                ((float)j - fy) * DX
            }; // DX covers both x and y dims as grid is composed of uniform squares
            const float2 affine = {(dpos.x * Q.x + dpos.y * Q.y), (dpos.x * Q.z + dpos.y * Q.w)};
            const uint32_t node = (by + j) * (uint32_t)MPM_GRID_X + (bx + i);

            atomicAdd(&grid[node].x, w * (vel.x * MASS + affine.x));
            atomicAdd(&grid[node].y, w * (vel.y * MASS + affine.y));
            atomicAdd(&grid[node].z, w * MASS);
        }
    }
}

constexpr int32_t n_cells = MPM_GRID_X * MPM_GRID_Y;
__global__ void gridKernel(float4* __restrict__ grid)
{
    const int32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;
    for (int32_t base = tid; base < n_cells; base += stride * 4) {
        float4 node[4];
        int32_t idx[4];

#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            idx[j] = base + j * stride;
            if (idx[j] < n_cells) { node[j] = grid[idx[j]]; }
        }

#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            if (idx[j] >= n_cells) { continue; }

            float4 v = node[j];
            if (v.z > 0.f) {
                const float inv_m  = 1.f / v.z;
                v.x               *= inv_m;
                v.y                = v.y * inv_m + GRAVITY * DT;

                const int32_t x = idx[j] % MPM_GRID_X;
                const int32_t y = idx[j] / MPM_GRID_X;

                if (x <= (int32_t)MPM_HALO && v.x < 0.f) {
                    v.x = 0.f;
                } else if (x >= (int32_t)MPM_GRID_X - 1 - (int32_t)MPM_HALO && v.x > 0.f) {
                    v.x = 0.f;
                }
                if (y <= (int32_t)MPM_HALO && v.y < 0.f) {
                    v.y = 0.f;
                } else if (y >= (int32_t)MPM_GRID_Y - 1 - (int32_t)MPM_HALO && v.y > 0.f) {
                    v.y = 0.f;
                }
            } else {
                v.x = 0.f;
                v.y = 0.f;
            }

            grid[idx[j]] = v;
        }
    }
}
__global__ void G2PKernel(
    const float4* __restrict__ grid,
    float2* __restrict__ pos,
    float2* __restrict__ vel,
    float4* __restrict__ C,
    float4* __restrict__ F,
    float* __restrict__ J,
    size_t sim_w,
    size_t sim_h,
    int32_t* num_points
)
{
    const int32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;
    for (int32_t i = tid; i < *num_points; i += stride) {
        gridToParticle(grid, pos[i], vel[i], C[i], F[i], J[i], sim_w, sim_h);
    }
}
__device__ void gridToParticle(
    const float4* grid,
    float2& pos,
    float2& vel,
    float4& C,
    float4& F,
    float& J,
    int32_t sim_w,
    int32_t sim_h
)
{
    const float px   = pos.x;
    const float gx   = gridCoord(px);
    const int32_t bx = (int32_t)floorf(gx - 0.5f);
    const float fx   = gx - (float)bx;

    float wx[3];
    wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
    wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
    wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);

    const float py   = pos.y;
    const float gy   = gridCoord(py);
    const int32_t by = (int32_t)floorf(gy - 0.5f);
    const float fy   = gy - (float)by;

    float wy[3];
    wy[0] = 0.5f * (1.5f - fy) * (1.5f - fy);
    wy[1] = 0.75f - (fy - 1.0f) * (fy - 1.0f);
    wy[2] = 0.5f * (fy - 0.5f) * (fy - 0.5f);

    vel      = {0.f, 0.f};
    float4 B = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float w     = wx[i] * wy[j];
            const float2 dpos = {
                ((float)i - fx) * DX,
                ((float)j - fy) * DX
            }; // DX covers both x and y dims as grid is composed of uniform squares
            const uint32_t node = (by + j) * (uint32_t)MPM_GRID_X + (bx + i);
            float2 v_i          = {grid[node].x, grid[node].y};

            vel.x += w * v_i.x;
            vel.y += w * v_i.y;

            const float2 wv = {w * v_i.x, w * v_i.y};

            B.x += wv.x * dpos.x;
            B.y += wv.x * dpos.y;
            B.z += wv.y * dpos.x;
            B.w += wv.y * dpos.y;
        }
    }
    const float s  = 4.f * INV_DX * INV_DX;
    pos.x         += vel.x * DT;
    pos.y         += vel.y * DT;
    C              = {s * B.x, s * B.y, s * B.z, s * B.w};
    handleOOB(pos, vel, sim_w, sim_h);

    float4 A;
    A.x  = 1 + C.x * DT;
    A.y  = C.y * DT;
    A.z  = C.z * DT;
    A.w  = 1 + C.w * DT;
    F    = matMul2D(A, F);
    J   *= det2D(A);
    J    = fminf(fmaxf(J, 0.1f), 10.f);
}
__device__ void handleOOB(
    float2& pos,
    float2& vel,
    int32_t sim_w,
    int32_t sim_h
)
{
    const float w = (float)sim_w;
    const float h = (float)sim_h;

    if (!isfinite(pos.x) || !isfinite(vel.x)) {
        pos.x = 0.5f * w;
        vel.x = 0.f;
    }
    if (!isfinite(pos.y) || !isfinite(vel.y)) {
        pos.y = 0.5f * h;
        vel.y = 0.f;
    }
    if (pos.x < 0.f) {
        pos.x = 0.f;
        vel.x = fmaxf(vel.x, 0.f);
    }
    if (pos.x > w) {
        pos.x = w;
        vel.x = fminf(vel.x, 0.f);
    }
    if (pos.y < 0.f) {
        pos.y = 0.f;
        vel.y = fmaxf(vel.y, 0.f);
    }
    if (pos.y > h) {
        pos.y = h;
        vel.y = fminf(vel.y, 0.f);
    }
}
__global__ void MPMOutputKernel(
    const float2* pos,
    const float2* vel,
    int32_t* num_points
)
{
    int32_t n = num_points[0];

    const int32_t tid = threadIdx.x + blockDim.x * blockIdx.x;
    for (int32_t i = tid; i < n; i += blockDim.x * gridDim.x) {
        const int32_t chunk = i / MPM_CHUNK_CAP;
        c_output.pos[i]     = pos[i];
        c_output.vel[i]     = vel[i];
        if (i == n - 1) {
            c_output.chunk_pop[chunk] = (i % MPM_CHUNK_CAP) + 1;
            num_points[1]             = n; // Updating slot 1 in case emitter kernel added anything to slot 0
        } else if ((i % MPM_CHUNK_CAP) == MPM_CHUNK_CAP - 1) {
            c_output.chunk_pop[chunk] = MPM_CHUNK_CAP;
        }
    }
}

// ===== Diagnostics ================================================

// Samples each MP's density two ways and accumulates the deviations from the reference density into stats:
// - Measured: the node masses in the MP's 3x3 stencil, interpolated with the same quadratic B-spline weights
//   as the transfers and divided by the cell area. Must run after gridKernel and before the grid is reset:
//   gridKernel normalises the momentum channels (x, y) into velocities but leaves the mass channel (z)
//   intact.
// - J-implied: the density the deformation history says the MP should have, 1/J relative to the reference.
// Each thread accumulates over a grid-stride loop, then reduces across its warp; lane 0 issues one set of
// double atomics per warp (native on sm_60+). stats must be zeroed beforehand (memset node in the graph).
__global__ void densitySampleKernel(
    const float4* __restrict__ grid,
    const float2* __restrict__ pos,
    const float* __restrict__ J,
    const int32_t* __restrict__ num_points,
    const float ref_density,
    MPMStats* __restrict__ stats
)
{
    const int32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;
    const int32_t n      = num_points[0];

    constexpr float inv_cell_area = INV_DX * INV_DX;
    const float inv_ref           = 1.f / ref_density;

    double x = 0., x2 = 0., xj = 0., xj2 = 0., cnt = 0.;
    for (int32_t i = tid; i < n; i += stride) {
        const float2 p = pos[i];

        const float gx   = gridCoord(p.x);
        const int32_t bx = (int32_t)floorf(gx - 0.5f);
        const float fx   = gx - (float)bx;
        const float gy   = gridCoord(p.y);
        const int32_t by = (int32_t)floorf(gy - 0.5f);
        const float fy   = gy - (float)by;

        const float wx[3] = {
            0.5f * (1.5f - fx) * (1.5f - fx),
            0.75f - (fx - 1.f) * (fx - 1.f),
            0.5f * (fx - 0.5f) * (fx - 0.5f)
        };
        const float wy[3] = {
            0.5f * (1.5f - fy) * (1.5f - fy),
            0.75f - (fy - 1.f) * (fy - 1.f),
            0.5f * (fy - 0.5f) * (fy - 0.5f)
        };

        float mass = 0.f;
#pragma unroll
        for (int32_t a = 0; a < 3; ++a) {
#pragma unroll
            for (int32_t b = 0; b < 3; ++b) {
                const uint32_t node  = (by + b) * (uint32_t)MPM_GRID_X + (bx + a);
                mass                += wx[a] * wy[b] * grid[node].z;
            }
        }
        const double dev    = (double)(mass * inv_cell_area * inv_ref) - 1.;
        const double dev_j  = 1. / (double)J[i] - 1.;
        x                  += dev;
        x2                 += dev * dev;
        xj                 += dev_j;
        xj2                += dev_j * dev_j;
        cnt                += 1.;
    }

    // Warp reduction: every lane reaches this point, so the full mask is safe
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        x   += __shfl_down_sync(0xFFFFFFFF, x, off);
        x2  += __shfl_down_sync(0xFFFFFFFF, x2, off);
        xj  += __shfl_down_sync(0xFFFFFFFF, xj, off);
        xj2 += __shfl_down_sync(0xFFFFFFFF, xj2, off);
        cnt += __shfl_down_sync(0xFFFFFFFF, cnt, off);
    }
    if ((threadIdx.x & 31) == 0 && cnt > 0.) {
        atomicAdd(&stats->x, x);
        atomicAdd(&stats->x2, x2);
        atomicAdd(&stats->xj, xj);
        atomicAdd(&stats->xj2, xj2);
        atomicAdd(&stats->n, cnt);
    }
}

// ===== Graph instantiation ========================================

void eng::instantiateMPMGraph(
    GraphEnv& g,
    MPMArena& mpm,
    bool diagnostics,
    float ref_density
)
{
    auto flip = [](int32_t x) { return x & 1; };

    CUDACHECK(cudaStreamCreateWithPriority(&g.stream, cudaStreamNonBlocking, g.priority));
    CUDACHECK(cudaEventCreateWithFlags(&g.tick_done, cudaEventDisableTiming));
    CUDACHECK(cudaEventCreate(&g.t0));
    CUDACHECK(cudaEventCreate(&g.t1));
    CUDACHECK(cudaGetLastError());
    CUDACHECK(cudaStreamSynchronize(g.stream));

    constexpr int32_t sim_w = MPM_X_CHUNKS * (int32_t)INNER_GRID_WIDTH * IMP_CELL_DIM;
    constexpr int32_t sim_h = MPM_Y_CHUNKS * (int32_t)INNER_GRID_WIDTH * IMP_CELL_DIM;

    constexpr size_t block_size = 256;
    constexpr size_t grid_size  = NUM_SMs * SATURATION / block_size;
    constexpr dim3 BD(block_size);
    constexpr dim3 GD(grid_size);

    // Graph instantiation
    CUDACHECK(cudaGraphCreate(&g.graph, 0));

    // Timer start
    cudaGraphNode_t start{};
    CUDACHECK(cudaGraphAddEventRecordNode(&start, g.graph, nullptr, 0, g.t0));
    cudaGraphNode_t prev = start;

    // clang-format off
    auto reset = addMemsetNode(g.graph, {}, mpm.grid[0], 4, MPM_GRID_X * MPM_GRID_Y * sizeof(float4) / 4);
    for (int32_t s = 0; s < MPM_SUBSTEPS; ++s) {
        prev = addKernelNode(g.graph, {prev, reset}, P2GKernel, BD, GD, 0,
                             mpm.grid[flip(s)], mpm.pos, mpm.vel, mpm.C, mpm.J, mpm.num_points);

        reset = addMemsetNode(g.graph, {prev}, mpm.grid[flip(s + 1)], 4, MPM_GRID_X * MPM_GRID_Y * sizeof(float4) / 4);

        if (diagnostics) { prev = addMemsetNode(g.graph, {prev}, mpm.stats, 4, sizeof(MPMStats) / 4); }

        prev = addKernelNode(g.graph, {prev}, gridKernel, BD, GD, 0, mpm.grid[flip(s)]);

        // Stats sampler
        if ((s == MPM_SUBSTEPS - 1) && diagnostics) {
            prev = addKernelNode(g.graph, {prev}, densitySampleKernel, BD, GD, 0,
                                 mpm.grid[flip(s)], mpm.pos, mpm.J, mpm.num_points, ref_density, mpm.stats);
        }

        prev = addKernelNode(g.graph, {prev}, G2PKernel, BD, GD, 0,
                             mpm.grid[flip(s)], mpm.pos, mpm.vel, mpm.C, mpm.F, mpm.J, sim_w, sim_h, mpm.num_points);
    }
    prev = addKernelNode(g.graph, {prev}, MPMOutputKernel, BD, GD, 0, mpm.pos, mpm.vel, mpm.num_points);

    // Timer end
    cudaGraphNode_t end{};
    CUDACHECK(cudaGraphAddEventRecordNode(&end, g.graph, &prev, 1, g.t1));

    // clang-format on
    CUDACHECK(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0));
}

// ===== Demo fluid emitter =====================================================

#include <curand_kernel.h>
// Injects atoms through the migration channels once per tick. Number of atoms generated depends on
__global__ void MPMEmitterKernel(
    const float2 origin,
    const float2 velocity,
    const int32_t width,
    const float spacing,
    const float jitter,
    const int32_t count,
    const uint64_t seed,
    float2* vel,
    float2* pos,
    float4* C,
    float4* F,
    float* J,
    int32_t* num_points
)
{
    if (count == 0 || width <= 0) { return; }

    // Stream frame: t along the flow, nrm across it.
    const float v_sqr = velocity.x * velocity.x + velocity.y * velocity.y;
    const float inv_v = (v_sqr > 1e-12f) ? rsqrtf(v_sqr) : 0.f;
    const float2 t    = {velocity.x * inv_v, velocity.y * inv_v};
    const float2 nrm  = {-t.y, t.x};

    float2 v = {velocity.x / TICK_DT, velocity.y / TICK_DT};

    const int32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = blockDim.x * gridDim.x;

    for (int32_t i = tid; i < count; i += stride) {
        const int32_t col  = i % width;
        const int32_t row  = i / width;
        const float across = ((float)col - 0.5f * (float)(width - 1)) * spacing;
        const float along  = -((float)row + 0.5f) * spacing; // trails the nozzle
        float2 p = {origin.x + nrm.x * across + t.x * along, origin.y + nrm.y * across + t.y * along};
        if (jitter > 0.f) {
            curandStatePhilox4_32_10_t rng;
            curand_init(seed, (uint64_t)i, 0ull, &rng);
            const float2 j2  = curand_normal2(&rng);
            p.x             += j2.x * jitter;
            p.y             += j2.y * jitter;
        }
        const int32_t idx        = i + num_points[1];
        const bool contributor   = idx < MPM_SCENE_CAP;
        const uint32_t active    = __activemask();
        const Bitmask contr_mask = __ballot_sync(active, contributor);
        if (contributor) {
            pos[idx] = p;
            vel[idx] = v;
            C[idx]   = {0, 0, 0, 0};
            F[idx]   = {1, 0, 0, 1};
            J[idx]   = 1;
        }
        if ((tid & (warpSize - 1)) == __ffs(active) - 1) {
            const int32_t warp_contribution = __popc(contr_mask);
            atomicAdd(&num_points[0], warp_contribution);
        }
    }
}
__host__ int32_t eng::hosePipe(
    const cudaStream_t stream,
    MPMArena& mpm,
    const float2 origin,
    const float2 velocity,
    const float nozzle_width,
    const float spacing,
    const float vel_jitter,
    const uint64_t tick
)
{
    const float speed   = sqrtf(velocity.x * velocity.x + velocity.y * velocity.y);
    const int32_t width = max(1, (int32_t)lroundf(nozzle_width / spacing));
    const int32_t rows  = max(1, (int32_t)lroundf(speed / spacing));
    const int32_t count = width * rows;
    if (count == 0) { return count; }
    dim3 block{256};
    dim3 grid{(count + 255u) / 256u};
    MPMEmitterKernel<<<grid, block, 0, stream>>>(
        origin,
        velocity,
        width,
        spacing,
        vel_jitter,
        count,
        tick,
        mpm.vel,
        mpm.pos,
        mpm.C,
        mpm.F,
        mpm.J,
        mpm.num_points
    );
    return count;
}
} // namespace eng