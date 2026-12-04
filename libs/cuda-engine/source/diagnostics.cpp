// Standard libs
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <system_error>
#include <vector>

// Cuda libs
#include <cuda_runtime_api.h>

// My libs
#include "cuda-engine/cuda-engine.h"

namespace fs = std::filesystem;
namespace eng
{
void endRow(
    std::ofstream& file,
    int32_t& head_count
);
void jsonPrologue(
    std::ofstream& json,
    const SimPresets& presets
);
void openCategory(
    std::ofstream& json,
    fs::path file_name,
    const bool first
);
void closeCategory(std::ofstream& json);
void jsonEpilogue(std::ofstream& json);
int32_t unwrap(
    const int32_t coord,
    const int32_t seam,
    const int32_t dim
)
{
    const int32_t r = coord + seam;
    return (r >= dim) ? r - dim : r;
}

// ===== Methods ============================================================================

void DiagnosticsArena::fields()
{
    constexpr size_t num_chunks = IMP_NUM_CHUNKS;
    constexpr size_t num_rows   = IMP_NUM_CHUNKS * INNER_GRID_WIDTH;
    constexpr size_t num_iters  = IMP_NUM_CHUNKS * (OUTER_ITERS + 1) * IMP_SUBSTEPS;
    constexpr size_t num_ss     = IMP_NUM_CHUNKS * IMP_SUBSTEPS;
    // Tier 1
    // Chunk fields
    tier_1_byte_range[0] = cursor;
    carve(chunk_status, h_chunk_status, num_chunks);
    carve(chunk_pop, h_chunk_pop, num_chunks);
    carve(peak_residents, h_peak_residents, num_chunks);
    carve(peak_migs, h_peak_migs, num_chunks);
    carve(clamped_vel, h_clamped_vel, num_chunks);
    carve(clamped_pos, h_clamped_pos, 2 * num_chunks);
    tier_1_byte_range[1] = cursor;

    // Tier 2
    if (mode >= DiagMode::TIER_2) {
        // Chunk fields
        tier_2_byte_range[0] = cursor;
        carve(KE, h_KE, num_chunks);
        carve(max_speed, h_max_speed, num_chunks);
        // Row fields
        carve(fld_count, h_fluid_count, num_rows);
        carve(fill_frac_sum, h_fill_frac_sum, num_rows);
        carve(fill_frac_sum_sq, h_fill_frac_sum_sq, num_rows);
        carve(fill_frac_max, h_fill_frac_max, num_rows);
        carve(pressure_sum, h_pressure_sum, num_rows);
        carve(pressure_min, h_pressure_min, num_rows);
        carve(pressure_max, h_pressure_max, num_rows);
        tier_2_byte_range[1] = cursor;
    }
    // Tier 3
    if (mode >= DiagMode::TIER_3) {
        // Substep fields
        tier_3_byte_range[0] = cursor;
        carve(body_b2_sum, h_body_b2_sum, num_ss);
        carve(body_proj_err2_sum, h_body_proj_err2_sum, num_ss);
        carve(body_proj_err_max, h_body_proj_err_max, num_ss);
        carve(body_fluid_count, h_body_fluid_count, num_ss);
        carve(seam_b2_sum, h_seam_b2_sum, num_ss);
        carve(seam_proj_err2_sum, h_seam_proj_err2_sum, num_ss);
        carve(seam_proj_err_max, h_seam_proj_err_max, num_ss);
        carve(seam_fluid_count, h_seam_fluid_count, num_ss);
        // Iteration fields
        carve(body_r2_sum, h_body_r2_sum, num_iters);
        carve(body_r_max, h_body_r_max, num_iters);
        carve(seam_r2_sum, h_seam_r2_sum, num_iters);
        carve(seam_r_max, h_seam_r_max, num_iters);
        tier_3_byte_range[1] = cursor;
    }
}

void DiagnosticsArena::chunkFields(const int32_t idx)
{
    logField(h_chunk_status[idx], "status", "particles", chunk_csv);
    logField(h_chunk_pop[idx], "population", "particles", chunk_csv);
    logField(h_peak_residents[idx], "peak_residents", "particles", chunk_csv);
    logField(h_peak_migs[idx], "peak_migrants", "particles", chunk_csv);
    logField(h_clamped_vel[idx], "clamped_velocities", "particles", chunk_csv);
    logField(h_clamped_pos[idx], "clamped_x", "particles", chunk_csv);
    logField(h_clamped_pos[idx + IMP_NUM_CHUNKS], "clamped_y", "particles", chunk_csv);
    if (mode >= DiagMode::TIER_2) {
        logField(h_KE[idx], "KE", "energy", chunk_csv);
        logField(h_max_speed[idx], "max_speed", "units per second", chunk_csv);
    }
}
void DiagnosticsArena::rowFields(const int32_t idx)
{
    logField(h_fluid_count[idx], "fluid_cells", "cells", row_csv);
    logField(h_fill_frac_sum[idx], "fill_fraction_sum", "NA", row_csv);
    logField(h_fill_frac_sum_sq[idx], "fill_fraction_sq_sum", "NA", row_csv);
    logField(h_fill_frac_max[idx], "fill_fraction_max", "NA", row_csv);
    logField(h_pressure_sum[idx], "pressure_sum", "units^2 per second", row_csv);
    logField(h_pressure_min[idx], "pressure_min", "units^2 per second", row_csv);
    logField(h_pressure_max[idx], "pressure_max", "units^2 per second", row_csv);
}
void DiagnosticsArena::iterBodyFields(const int32_t idx)
{
    logField(h_body_r2_sum[idx], "residual_sq_sum", "(units^2 per second)^2", iter_csv);
    logField(h_body_r_max[idx], "residual_max", "units^2 per second", iter_csv);
}
void DiagnosticsArena::iterSeamFields(const int32_t idx)
{
    logField(h_seam_r2_sum[idx], "residual_sq_sum", "(units^2 per second)^2", iter_csv);
    logField(h_seam_r_max[idx], "residual_max", "units^2 per second", iter_csv);
}
void DiagnosticsArena::substepBodyFields(const int32_t idx)
{
    logField(h_body_b2_sum[idx], "b_sq_sum", "(units^2 per second)^2", substep_csv);
    logField(h_body_proj_err2_sum[idx], "projection_error_sq_sum", "(units^2 per second)^2", substep_csv);
    logField(h_body_proj_err_max[idx], "projection_error_max", "units^2 per second", substep_csv);
    logField(h_body_fluid_count[idx], "fluid_cells", "cells", substep_csv);
}
void DiagnosticsArena::substepSeamFields(const int32_t idx)
{
    logField(h_seam_b2_sum[idx], "b_sq_sum", "(units^2 per second)^2", substep_csv);
    logField(h_seam_proj_err2_sum[idx], "projection_error_sq_sum", "(units^2 per second)^2", substep_csv);
    logField(h_seam_proj_err_max[idx], "projection_error_max", "units^2 per second", substep_csv);
    logField(h_seam_fluid_count[idx], "fluid_cells", "cells", substep_csv);
}
void DiagnosticsArena::chunkLoop()
{
    if (chunk_csv.file.is_open()) {
        int32_t loop_bound = initialised ? IMP_NUM_CHUNKS : 1;
        for (int32_t i = 0; i < loop_bound; ++i) {
            const int32_t x  = i % IMP_X_CHUNKS;
            const int32_t y  = i / IMP_X_CHUNKS;
            const int32_t cx = unwrap(x, torus.x, IMP_X_CHUNKS);
            const int32_t cy = unwrap(y, torus.y, IMP_Y_CHUNKS);

            logField(tick, "tick", "tick", chunk_csv);
            logField(cx, "cx", "chunk", chunk_csv);
            logField(cy, "cy", "chunk", chunk_csv);
            chunkFields(i);
            endRow(chunk_csv.file, chunk_csv.head_count);
        }
    } else if (mode != DiagMode::NONE) {
        std::cerr << "Failed to open " << "chunk.csv" << ": " << std::generic_category().message(errno)
                  << std::endl;
    }
}
void DiagnosticsArena::rowLoop()
{
    if (row_csv.file.is_open()) {
        const int32_t loop_bound = initialised ? IMP_NUM_CHUNKS * INNER_GRID_WIDTH : 1;
        for (int32_t idx = 0; idx < loop_bound; ++idx) {
            const int32_t x   = idx % IMP_X_CHUNKS;
            const int32_t r   = idx / IMP_X_CHUNKS;
            const int32_t row = r % INNER_GRID_WIDTH;
            const int32_t y   = r / INNER_GRID_WIDTH;
            const int32_t cx  = unwrap(x, torus.x, IMP_X_CHUNKS);
            const int32_t cy  = unwrap(y, torus.y, IMP_Y_CHUNKS);

            logField(tick, "tick", "tick", row_csv);
            logField(cx, "cx", "chunk", row_csv);
            logField(cy, "cy", "chunk", row_csv);
            logField(row, "row", "row", row_csv);
            rowFields(idx);
            endRow(row_csv.file, row_csv.head_count);
        }
    } else if (mode != DiagMode::NONE) {
        std::cerr << "Failed to open row.csv: " << std::generic_category().message(errno) << std::endl;
    }
}
void DiagnosticsArena::iterLoop()
{
    // Per substep: OUTER_ITERS pre-iteration samples, then the final residual at iter == OUTER_ITERS
    constexpr int32_t ITER_SLOTS = OUTER_ITERS + 1;

    if (iter_csv.file.is_open()) {
        const int32_t loop_bound = initialised ? IMP_NUM_CHUNKS * IMP_SUBSTEPS * ITER_SLOTS : 1;
        const int32_t regions    = initialised ? 2 : 1; // Header pass writes a single row of column names
        for (int32_t idx = 0; idx < loop_bound; ++idx) {
            // Slot layout: [chunk][substep][iter]
            const int32_t iter = idx % ITER_SLOTS;
            const int32_t ss_idx =
                idx / ITER_SLOTS; // Matches the substep arrays: chunk * IMP_SUBSTEPS + substep
            const int32_t substep = ss_idx % IMP_SUBSTEPS;
            const int32_t chunk   = ss_idx / IMP_SUBSTEPS;

            // Skip chunk-substeps with no fluid cells as all fields will be empty
            if (initialised && (h_body_fluid_count[ss_idx] + h_seam_fluid_count[ss_idx] == 0)) { continue; }

            const int32_t cx = unwrap(chunk % IMP_X_CHUNKS, torus.x, IMP_X_CHUNKS);
            const int32_t cy = unwrap(chunk / IMP_X_CHUNKS, torus.y, IMP_Y_CHUNKS);
            for (int32_t r = 0; r < regions; ++r) {
                logField(tick, "tick", "tick", iter_csv);
                logField(substep, "substep", "substep", iter_csv);
                logField(iter, "iteration", "iteration", iter_csv);
                logField(r, "region", "0 = body, 1 = seam", iter_csv);
                logField(cx, "cx", "chunk", iter_csv);
                logField(cy, "cy", "chunk", iter_csv);
                if (r == 0) {
                    iterBodyFields(idx);
                } else {
                    iterSeamFields(idx);
                }
                endRow(iter_csv.file, iter_csv.head_count);
            }
        }
    } else if (mode != DiagMode::NONE) {
        std::cerr << "Failed to open iter.csv: " << std::generic_category().message(errno) << std::endl;
    }
}

void DiagnosticsArena::substepLoop()
{
    if (substep_csv.file.is_open()) {
        const int32_t loop_bound = initialised ? IMP_NUM_CHUNKS * IMP_SUBSTEPS : 1;
        const int32_t regions    = initialised ? 2 : 1; // Header pass writes a single row of column names
        for (int32_t idx = 0; idx < loop_bound; ++idx) {
            // Slot layout: [chunk][substep]
            const int32_t substep = idx % IMP_SUBSTEPS;
            const int32_t chunk   = idx / IMP_SUBSTEPS;

            // Skip chunk-substeps with no fluid cells, as all fields will be empty
            if (initialised && (h_body_fluid_count[idx] + h_seam_fluid_count[idx] == 0)) { continue; }

            const int32_t cx = unwrap(chunk % IMP_X_CHUNKS, torus.x, IMP_X_CHUNKS);
            const int32_t cy = unwrap(chunk / IMP_X_CHUNKS, torus.y, IMP_Y_CHUNKS);
            for (int32_t r = 0; r < regions; ++r) {
                logField(tick, "tick", "tick", substep_csv);
                logField(substep, "substep", "substep", substep_csv);
                logField(r, "region", "0 = body, 1 = seam", substep_csv);
                logField(cx, "cx", "chunk", substep_csv);
                logField(cy, "cy", "chunk", substep_csv);
                if (r == 0) {
                    substepBodyFields(idx);
                } else {
                    substepSeamFields(idx);
                }
                endRow(substep_csv.file, substep_csv.head_count);
            }
        }
    } else if (mode != DiagMode::NONE) {
        std::cerr << "Failed to open substep.csv: " << std::generic_category().message(errno) << std::endl;
    }
}
#pragma warning(push)
#pragma warning(disable : 4100)
cudaGraphNode_t DiagnosticsArena::deviceToHostNode(
    GraphEnv& g,
    std::initializer_list<cudaGraphNode_t> deps
)
{
    cudaGraphNode_t n{};
#if !COMPUTE_SANITIZER // No uploads needed during compute-sanitizer runs. Including them adds unnecessary
                       // complexity due to granular memory partitioning under COMPUTE_SANITZER mode.
    const size_t bytes                 = (mode > DiagMode::NONE) ? total_bytes : tier_1_byte_range[1];
    const cudaGraphNode_t* memset_deps = deps.begin();
    size_t num_memset_deps             = deps.size();
    cudaGraphNode_t memcpy_node{};
    CUDACHECK(cudaGraphAddMemcpyNode1D(
        &memcpy_node,
        g.graph,
        deps.begin(),
        deps.size(),
        h_base,
        base,
        bytes,
        cudaMemcpyDeviceToHost
    ));
    memset_deps     = &memcpy_node;
    num_memset_deps = 1;
    cudaMemsetParams p{};
    p.dst         = base;
    p.value       = 0u;
    p.pitch       = 0;
    p.elementSize = 1;
    p.width       = bytes;
    p.height      = 1;
    cudaGraphNode_t memset_node{};
    CUDACHECK(cudaGraphAddMemsetNode(&memset_node, g.graph, memset_deps, num_memset_deps, &p));
    return memset_node;
#endif

    return n;
}
#pragma warning(pop)
void DiagnosticsArena::saveData(
    const uint64_t current_tick,
    const int2 current_torus
)
{ // clang-format off
    tick  = current_tick;
    torus = current_torus;
    if (mode >= DiagMode::TIER_1) { chunkLoop(); } // Includes some tier 2 fields when (mode >= TIER_2)
    if (mode >= DiagMode::TIER_2) { rowLoop(); }
    if (mode >= DiagMode::TIER_3) { iterLoop(); substepLoop(); }
} // clang-format on

void DiagnosticsArena::initDiagFiles(
    const fs::path directory // Working directory for the diagnostics data
)
{ // clang-format off
    folder = directory;
    if (mode == DiagMode::NONE) { return; }

    fs::path path = folder / "diagnostics.json";
    json.file.open(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!json.file.is_open() && (mode != DiagMode::NONE)) {
        std::cerr << "Failed to open " << "diagnostics.json" << ": " << std::generic_category().message(errno) << std::endl;
    }
    jsonPrologue(json.file, getPresets());
    bool first = true;
    if (mode >= DiagMode::TIER_1) { 
        initFile("chunk", chunk_csv, &DiagnosticsArena::chunkLoop, first); 
    }
    if (mode >= DiagMode::TIER_2) { 
        initFile("row", row_csv, &DiagnosticsArena::rowLoop, first); 
    }
    if (mode >= DiagMode::TIER_3) {
        initFile("iter", iter_csv, &DiagnosticsArena::iterLoop, first);
        initFile("substep", substep_csv, &DiagnosticsArena::substepLoop, first);
    }
    jsonEpilogue(json.file);
    initialised = true;
} // clang-format on

void DiagnosticsArena::initFile(
    const fs::path file_name,
    FileEnv& target,
    void (DiagnosticsArena::*fieldLoop)(),
    bool& first
)
{
    fs::path file_name_dot_csv  = file_name;
    file_name_dot_csv          += ".csv";
    fs::path path               = folder / file_name_dot_csv;
    target.file.open(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (target.file.is_open()) {
        openCategory(json.file, file_name, (json.head_count++ == 0));
        target.file << std::setprecision(std::numeric_limits<float>::max_digits10);
        (this->*fieldLoop)();
        closeCategory(json.file);
    } else if (!target.file.is_open() && (mode != DiagMode::NONE)) {
        std::cerr << "Failed to open " << path << ": " << std::generic_category().message(errno) << std::endl;
    }
    first = false;
}

template <typename T>
void DiagnosticsArena::carve(
    T*& device_ptr,
    HostSpan<T>& host_span,
    size_t count
)
{
    const size_t bytes = count * sizeof(T);
#if COMPUTE_SANITIZER
    CUDACHECK(cudaMalloc((void**)&device_ptr, bytes));
    CUDACHECK(cudaMemset(device_ptr, 0, bytes));
    CUDACHECK(cudaMallocHost((void**)&host_span.ptr, bytes));
    memset(host_span.ptr, 0, bytes);
    splits.push_back(device_ptr);
    h_splits.push_back(host_span.ptr);
#else
    if (base) {
        device_ptr    = (T*)(base + cursor);
        host_span.ptr = (T*)(h_base + cursor);
    }
    cursor         += alignUp(bytes, 128u);
    host_span.size  = count;
#endif
}

template <typename T>
void DiagnosticsArena::logField(
    const T datum,
    const char* header,
    const char* unit,
    FileEnv& dest
)
{
    const bool first = (dest.head_count++ == 0);
    if (initialised) {
        dest.file << (first ? "" : ",") << datum;
    } else {
        dest.file << (first ? "" : ",") << header;
        json.file << (first ? "" : ",");
        json.file << "\n        \"" << header << "\": \"" << unit << "\"";
    }
}

void DiagnosticsArena::diagBuild(DiagMode diag_mode)
{
    mode = diag_mode;
#if COMPUTE_SANITIZER
    fields(); // Allocates
#else
    fields(); // Measures
    total_bytes = cursor;
    CUDACHECK(cudaMalloc((void**)&base, total_bytes));
    CUDACHECK(cudaMemset(base, 0, total_bytes));
    CUDACHECK(cudaMallocHost((void**)&h_base, total_bytes));
    memset(h_base, 0, total_bytes);
    cursor = 0;
    fields(); // Assigns
#endif
}
void DiagnosticsArena::diagDemolish()
{
#if COMPUTE_SANITIZER
    for (void* p : splits) { CUDACHECK(cudaFree(p)); }
    for (void* p : h_splits) { CUDACHECK(cudaFreeHost(p)); }
#else
    if (base) { CUDACHECK(cudaFree(base)); }
    if (h_base) { CUDACHECK(cudaFreeHost(h_base)); }
#endif
    chunk_csv.file.close();
}

// ===== Helpers and Containers =============================================================

void jsonPrologue(
    std::ofstream& json,
    const SimPresets& presets
)
{
    json << std::setprecision(std::numeric_limits<float>::max_digits10);
    json << "{";
    json << "\n  \"presets\": {";
    json << "\n    \"x_chunks\": " << presets.x_chunks;
    json << ",\n    \"y_chunks\": " << presets.y_chunks;
    json << ",\n    \"substeps\": " << presets.substeps;
    json << ",\n    \"outer_iters\": " << presets.outer_iters;
    json << ",\n    \"inner_iters\": " << presets.inner_iters;
    json << ",\n    \"kernels\": " << presets.kernels;
    json << ",\n    \"resident_cap\": " << presets.resident_cap;
    json << ",\n    \"migrant_cap\": " << presets.migrant_cap;
    json << ",\n    \"N\": " << presets.N;
    json << ",\n    \"dt\": " << presets.dt;
    json << ",\n    \"dx\": " << presets.dx;
    json << ",\n    \"gravity\": " << presets.gravity;
    json << ",\n    \"nu\": " << presets.nu; // Kinematic viscosity
    json << ",\n    \"friction\": " << presets.friction;
    json << ",\n    \"beta\": " << presets.beta;
    json << ",\n    \"omega\": " << presets.omega;
    json << ",\n    \"fluid_thresh\": " << presets.fluid_thresh;
    json << ",\n    \"projected\": " << (presets.projected ? "true" : "false");
    json << "\n  },\n  \"categories\": [";
}

void openCategory(
    std::ofstream& json,
    fs::path file_name,
    const bool first
)
{
    if (!first) { json << ","; }
    json << "\n    {";
    json << "\n      \"file name\": " << file_name << ",";
    json << "\n      \"data\": {";
}
void closeCategory(std::ofstream& json)
{
    json << "\n      }";
    json << "\n    }";
}
void jsonEpilogue(std::ofstream& json)
{
    json << "\n  ]";
    json << "\n}" << std::endl;
}
void inline endRow(
    std::ofstream& file,
    int32_t& head_count
)
{
    file << "\n";
    head_count = 0;
}
} // namespace eng