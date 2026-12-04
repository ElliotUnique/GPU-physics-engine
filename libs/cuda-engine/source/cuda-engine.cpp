// Standard libs
#include <algorithm>
#include <cstring>
#include <vector>

// Cuda libs
#include <cuda_runtime_api.h>

// My libs
#include "cuda-engine/cuda-engine.h"

namespace eng
{

// ===== GraphEnv ==========================================================

GraphEnv::~GraphEnv()
{
    if (exec) { cudaGraphExecDestroy(exec); }
    if (graph) { cudaGraphDestroy(graph); }
    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    if (t1) { cudaEventDestroy(t1); }
    if (t0) { cudaEventDestroy(t0); }
    if (tick_done) { cudaEventDestroy(tick_done); }
}

// ===== DeviceArena =======================================================

void DeviceArena::build()
{
#if COMPUTE_SANITIZER
    fields(); // Allocates
#else
    fields(); // Measures
    total_bytes   = cursor;
    h_total_bytes = h_cursor;
    CUDACHECK(cudaMalloc((void**)&base, total_bytes));
    CUDACHECK(cudaMemset(base, 0, total_bytes));
    if (h_total_bytes > 0) { // Pinned host mirror, only for arenas with host spans
        CUDACHECK(cudaMallocHost((void**)&h_base, h_total_bytes));
        memset(h_base, 0, h_total_bytes);
    }
    cursor   = 0;
    h_cursor = 0;
    fields(); // Assigns
#endif
}

void DeviceArena::demolish()
{
#if COMPUTE_SANITIZER
    for (void* p : splits) { cudaFree(p); }
    for (void* p : h_splits) { cudaFreeHost(p); }
#else
    if (base) { cudaFree(base); }
    if (h_base) { cudaFreeHost(h_base); }
#endif
}

// ===== OutputArena ======================================================

void OutputArena::fields()
{
    carve(pos, chunk_cap * num_chunks);
    carve(vel, chunk_cap * num_chunks);
    carve(chunk_pop, num_chunks);
}

// ===== OutputBuffer ======================================================

// clang-format off
OutputBuffer::OutputBuffer(
    int32_t x_chks,
    int32_t y_chks,
    float chk_dim,
    int32_t chk_cap
)
    : buffer{
          {(size_t)x_chks * y_chks, (size_t)chk_cap},
          {(size_t)x_chks * y_chks, (size_t)chk_cap},
          {(size_t)x_chks * y_chks, (size_t)chk_cap}
      },
      x_chunks(x_chks),
      y_chunks(y_chks),
      chunk_cap(chk_cap),
      chunk_dim(chk_dim) {}
// clang-format on

// Rotates through the triple buffer. Only the read slot needs atomic ops as the writer owns the OutputBuffer
// variable.
void OutputBuffer::roll()
{
    read_slot.store(write_slot, std::memory_order_release);
    write_slot = (write_slot + 1) % 3;
}
View OutputBuffer::createView(const int32_t s)
{
    View v;
    v.slot      = s;
    v.pos       = buffer[s].pos;
    v.vel       = buffer[s].vel;
    v.chunk_pop = buffer[s].chunk_pop;
    v.x_chunks  = x_chunks;
    v.y_chunks  = y_chunks;
    v.chunk_dim = chunk_dim;
    v.chunk_cap = chunk_cap;
    return v;
}
// Returns the View of the most recently completed, renderable tick output buffer.
View OutputBuffer::readTarget() { return createView(read_slot.load()); }
// Returns the View of the currently-under-construction tick output buffer.
View OutputBuffer::writeTarget() { return createView(write_slot); }

// ===== PBF ===============================================================

void PBFArena::fields()
{
    constexpr size_t cells           = PBF_NUM_CHUNKS * PBF_GRID_SIZE;
    constexpr size_t atoms           = PBF_NUM_CHUNKS * PBF_CHUNK_CAP;
    constexpr size_t chunks_extended = (size_t)((PBF_X_CHUNKS + 2) * (PBF_Y_CHUNKS + 2));
    constexpr size_t migrants        = chunks_extended * PBF_MIG_CAP;
    constexpr size_t halo_cells      = PBF_NUM_CHUNKS * PBF_HALO_CELLS;
    constexpr size_t halo_atoms      = PBF_NUM_CHUNKS * PBF_HALO_ATOMS;
    constexpr size_t stat_storage    = PBF_SUBSTEPS * (PBF_ITERS + 1);

    carve(offsets, cells);
    carve(pos[0], atoms);
    carve(pos[1], atoms);
    carve(vel, atoms);
    carve(lambda, atoms);
    carve(chunk_pop, PBF_NUM_CHUNKS);
    carve(mig_pos, migrants);
    carve(mig_vel, migrants);
    carve(mig_count, chunks_extended);
    carve(halo_offsets, halo_cells);
    carve(halo_pos[0], halo_atoms);
    carve(halo_pos[1], halo_atoms);
    carve(halo_vel, halo_atoms);
    carve(halo_lambda, halo_atoms);
    carve(stats, stat_storage);
}

// ===== MPM ===============================================================

void MPMArena::fields()
{
    constexpr size_t grid_cells = MPM_GRID_X * MPM_GRID_Y;
    carve(grid[0], grid_cells);
    carve(grid[1], grid_cells);
    carve(pos, MPM_SCENE_CAP);
    carve(vel, MPM_SCENE_CAP);
    carve(C, MPM_SCENE_CAP);
    carve(F, MPM_SCENE_CAP);
    carve(J, MPM_SCENE_CAP);
    carve(num_points, 2);
    carve(stats, 1);
}

// ===== Implicit MPM ======================================================

void ImpMPMArena::fields()
{
    constexpr size_t chunks    = (size_t)IMP_NUM_CHUNKS;
    constexpr size_t cells     = (size_t)CELL_GRID_SIZE * IMP_NUM_CHUNKS;
    constexpr size_t faces     = (size_t)FACE_GRID_SIZE * IMP_NUM_CHUNKS;
    constexpr size_t particles = (size_t)IMP_CHUNK_CAP * IMP_NUM_CHUNKS;
    constexpr size_t emitters  = (size_t)EMITTER_CAP;

    // Chunk data
    carve(chunk_pop, chunks);
    carve(migrant_pop, chunks);
    carve(chunk_status, chunks);
    carve(fluid_status, chunks);
    // Coarse correction data
    carve(dgnl, chunks);
    carve(rhs, chunks);
    carve(sx, chunks);
    carve(sy, chunks);
    carve(e, chunks);
    // Grid data: cells
    carve(cell_type, cells);
    carve(b, cells);
    carve(p_hat[0], cells);
    carve(p_hat[1], cells);
    // Grid data: faces
    carve(u_vel, faces);
    carve(u_mass, faces);
    carve(v_vel, faces);
    carve(v_mass, faces);
    // Particle data
    carve(pos_x, particles);
    carve(pos_y, particles);
    carve(vel_x, particles);
    carve(vel_y, particles);
    carve(C_11, particles);
    carve(C_12, particles);
    carve(C_21, particles);
    carve(C_22, particles);
    // Emitter data
    carve(emit_params, h_emit_params, emitters);
    carve(emit_state, emitters);
}

} // namespace eng