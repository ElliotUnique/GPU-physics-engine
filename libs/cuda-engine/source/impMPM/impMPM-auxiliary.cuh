

// ===== Fluid Gen ==========================================================================

__device__ __forceinline__ void populateCell(
    float* pos_x,
    float* pos_y,
    float* vel_x,
    float* vel_y,
    const float x_0,
    const float y_0,
    const int32_t start_idx,
    const float jitter // Fraction of MAX_VEL
)
{
    int32_t idx = start_idx;
#pragma unroll
    for (int32_t i = 0; i < IMP_CELL_DIM; ++i) {
#pragma unroll
        for (int32_t j = 0; j < IMP_CELL_DIM; ++j) {
            const float x = ((float)(i + 0.5f) + x_0);
            const float y = ((float)(j + 0.5f) + y_0);

            pos_x[idx] = x;
            pos_y[idx] = y;

            uint32_t vx_hash = __float2uint_rz(x);
            uint32_t vy_hash = __float2uint_rz(y);
            vx_hash          = hash(vx_hash ^ hash(2 * start_idx));
            vy_hash          = hash(vy_hash ^ hash(2 * start_idx + 1));
            const float vx   = __uint2float_rz(vx_hash >> 8) * 0x1p-24f - 0.5f;
            const float vy   = __uint2float_rz(vy_hash >> 8) * 0x1p-24f - 0.5f;

            vel_x[idx]   = vx * (VEL_MAX * jitter);
            vel_y[idx++] = vy * (VEL_MAX * jitter);
        }
    }
}

struct SeedRange
{
    int32_t x_start, y_start; // Chunk-relative start cell
    int32_t x_cells;          // Row width of the seeded rectangle (row-major fill stride)
    int32_t num_cells;        // Cells actually seeded after the RESIDENT_CAP clamp
};

// Seeded cell range for the chunk at scene coords (scene_x, scene_y)
__host__ __device__ __forceinline__ SeedRange seedRange(
    const int32_t scene_x,
    const int32_t scene_y,
    const float x_lo,
    const float x_hi,
    const float y_lo,
    const float y_hi
)
{
    const float x_LB = (float)(scene_x * INNER_GRID_WIDTH);
    const float x_UB = x_LB + (float)INNER_GRID_WIDTH;
    const float y_LB = (float)(scene_y * INNER_GRID_WIDTH);
    const float y_UB = y_LB + (float)INNER_GRID_WIDTH;

    const bool in_range = (x_lo < x_UB) && (x_hi >= x_LB) && (y_lo < y_UB) && (y_hi >= y_LB);

    const int32_t x_start = (int32_t)(floorf(fmaxf(x_LB, x_lo)) - x_LB);
    const int32_t x_end   = (int32_t)(floorf(fminf(x_UB, x_hi)) - x_LB);
    const int32_t y_start = (int32_t)(floorf(fmaxf(y_LB, y_lo)) - y_LB);
    const int32_t y_end   = (int32_t)(floorf(fminf(y_UB, y_hi)) - y_LB);

    const int32_t x_cells = x_end - x_start;
    const int32_t y_cells = y_end - y_start;

    constexpr int32_t MAX_CELLS = RESIDENT_CAP / PPC; // Whole cells only
    int32_t num_cells           = (in_range && x_cells > 0 && y_cells > 0) ? x_cells * y_cells : 0;
    num_cells                   = (num_cells < MAX_CELLS) ? num_cells : MAX_CELLS;

    return {x_start, y_start, x_cells, num_cells};
}

__device__ __forceinline__ void step(
    int32_t& x,
    int32_t& y,
    const int32_t x_step,
    const int32_t y_step,
    const int32_t stride
)
{
    const bool overshot  = (x + x_step >= stride);
    x                   += x_step - (overshot ? stride : 0);
    y                   += y_step + (overshot ? 1 : 0);
}

constexpr int32_t POP_BLOCKSIZE = 256;
constexpr int32_t POP_BLOCKS    = SATURATION / POP_BLOCKSIZE;
// For initialisation tests only
__global__ void __launch_bounds__(POP_BLOCKSIZE, POP_BLOCKS) populateKernel(
    float* __restrict__ pos_x, 
    float* __restrict__ pos_y,
    float* __restrict__ vel_x, 
    float* __restrict__ vel_y, 
    int32_t* __restrict__ chunk_pop,
    const float x_lo,
    const float x_hi,
    const float y_lo,
    const float y_hi,
    const float jitter // Fraction of MAX_VEL
)
{
    constexpr int32_t CELLS_PER_THREAD = (INNER_GRID_SIZE + POP_BLOCKSIZE - 1) / POP_BLOCKSIZE;

    const int32_t tid       = threadIdx.x;
    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;
    const int32_t base      = chunk_num * IMP_CHUNK_CAP;

    const int32_t scene_x = wrapX<IMP_X_CHUNKS>(chunk.x, c_torus);
    const int32_t scene_y = wrapY<IMP_Y_CHUNKS>(chunk.y, c_torus);
    const SeedRange r     = seedRange(scene_x, scene_y, x_lo, x_hi, y_lo, y_hi);
    if (r.num_cells == 0) { return; }
    if (tid == 0) { chunk_pop[chunk_num] = r.num_cells * PPC; }

    const int32_t x_step = POP_BLOCKSIZE % r.x_cells;
    const int32_t y_step = POP_BLOCKSIZE / r.x_cells;
    int32_t i            = tid % r.x_cells;
    int32_t j            = tid / r.x_cells;
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = i + j * r.x_cells;
        if (cell >= r.num_cells) { break; }
        const int32_t idx_0 = PPC * cell + base;
        const float x_0     = (float)(i + r.x_start) * IMP_CELL_DIM;
        const float y_0     = (float)(j + r.y_start) * IMP_CELL_DIM;
        populateCell(pos_x, pos_y, vel_x, vel_y, x_0, y_0, idx_0, jitter);
        step(i, j, x_step, y_step, r.x_cells);
    }
}

// For initialisation tests only
__host__ int32_t eng::populateImpMPM(
    ImpMPMArena& imp,
    const float2 volume, // Global (X, Y) dims of the fluid rectangle in units of grid cell width
    const float2 centre, // Centre point of the fluid rectangle
    const cudaStream_t stream,
    const float jitter // Fraction of MAX_VEL
)
{
    constexpr float X_UB = (float)IMP_X_CHUNKS * INNER_GRID_WIDTH;
    constexpr float Y_UB = (float)IMP_Y_CHUNKS * INNER_GRID_WIDTH;

    const float x_lo = fmaxf(0, centre.x - (volume.x * 0.5f));
    const float x_hi = fminf(X_UB, centre.x + (volume.x * 0.5f));
    const float y_lo = fmaxf(0, centre.y - (volume.y * 0.5f));
    const float y_hi = fminf(Y_UB, centre.y + (volume.y * 0.5f));

    const dim3 grid  = dim3(IMP_X_CHUNKS, IMP_Y_CHUNKS);
    const dim3 block = dim3(POP_BLOCKSIZE);
    populateKernel<<<grid, block, 0, stream>>>(
        imp.pos_x,
        imp.pos_y,
        imp.vel_x,
        imp.vel_y,
        imp.chunk_pop,
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        jitter
    );

    int32_t total = 0;
    for (int32_t sy = 0; sy < IMP_Y_CHUNKS; ++sy) {
        for (int32_t sx = 0; sx < IMP_X_CHUNKS; ++sx) {
            total += seedRange(sx, sy, x_lo, x_hi, y_lo, y_hi).num_cells * PPC;
        }
    }
    return total;
}

constexpr int32_t EMIT_BLOCKSIZE  = 64;
constexpr int32_t EMIT_BLOCKS     = SATURATION / (2 * EMIT_BLOCKSIZE);
constexpr float SPACING           = RHO_0;
constexpr float CHUNK_W           = DX * INNER_GRID_WIDTH;
constexpr float LOCAL_MAX         = CHUNK_W * (1.f - 1e-6f);
constexpr float MAX_JUMP          = 4.f * DX; // larger origin moves snap instead of smearing
constexpr float MAX_JUMP_SQ       = MAX_JUMP * MAX_JUMP;
constexpr bool INHERIT_NOZZLE_VEL = false; // add nozzle motion to particle velocity

// Constructs a rectangular grid (height = nozzle width, length = emitter speed * dt) and places a particle at
// the centre of each grid cell, with the bottom-leftmost particle at (0,0). The particle grid is then shifted
// down by 1/2 the height and rotated to point in the specified direction, after which particle positions are
// interpolated to smooth discontinuity with the previous tick's emitter output. The new particles are then
// injected directly into the destination chunks' resident pools if space is available.
__global__ __launch_bounds__(EMIT_BLOCKSIZE, EMIT_BLOCKS) void emitterKernel(
    float* __restrict__ pos_x,
    float* __restrict__ pos_y,
    float* __restrict__ vel_x,
    float* __restrict__ vel_y,
    float* __restrict__ C_11,
    float* __restrict__ C_12,
    float* __restrict__ C_21,
    float* __restrict__ C_22,
    int32_t* __restrict__ chunk_pop,
    const EmitterParams* __restrict__ g_params,
    EmitterState* __restrict__ g_state
)
{
    const int32_t tid          = threadIdx.x;
    const int32_t emitter      = blockIdx.x;
    const EmitterParams params = g_params[emitter];
    if (!params.active || params.speed <= 0.f) { return; } // uniform across the block

    const EmitterState state = g_state[emitter];
    const bool fresh         = (state.id != params.id);
    const float phase        = fresh ? 0.f : state.phase;

    // Previous pose: snap on new slot, large jump, or direction flip (> 90°)
    const float2 jump        = {params.origin.x - state.prev_origin.x, params.origin.y - state.prev_origin.y};
    const float dir_dot      = params.dir.x * state.prev_dir.x + params.dir.y * state.prev_dir.y;
    const bool snap          = fresh || (jump.x * jump.x + jump.y * jump.y > MAX_JUMP_SQ) || (dir_dot < 0.f);
    const float2 prev_origin = snap ? params.origin : state.prev_origin;
    const float2 prev_dir    = snap ? params.dir : state.prev_dir;

    // Compute emitter rectangle dims
    const float travel    = phase + params.speed * TICK_DT;
    const int32_t rows    = (int32_t)floorf(travel / SPACING);
    const float new_phase = travel - (float)rows * SPACING; // new phase = old phase + length modulo spacing
    const int32_t cols    = max((int32_t)lroundf(params.width / SPACING), 1);

    __syncthreads(); // every thread has read the old state
    if (tid == 0) { g_state[emitter] = {new_phase, params.id, params.origin, params.dir}; }

    const float inv_speed = 1.f / params.speed; // Earlier return guard prevents params.speed = 0
    const float inv_dt    = 1.f / TICK_DT;
    const float2 d_origin = {prev_origin.x - params.origin.x, prev_origin.y - params.origin.y};
    const float2 d_dir    = {prev_dir.x - params.dir.x, prev_dir.y - params.dir.y};
    const float2 v_nozzle =
        INHERIT_NOZZLE_VEL ? float2{-d_origin.x * inv_dt, -d_origin.y * inv_dt} : float2{0.f, 0.f};

    for (int32_t k = tid; k < rows * cols; k += blockDim.x) {
        const int32_t row = k / cols;
        const int32_t col = k % cols;

        // Emitter frame: d downstream, t across the nozzle (centred)
        const float d   = new_phase + (float)row * SPACING;
        const float t   = ((float)col + 0.5f - 0.5f * (float)cols) * SPACING;
        const float tau = d * inv_speed;            // time since this row left the nozzle
        const float s   = fminf(tau * inv_dt, 1.f); // 0 = current pose, 1 = previous pose

        // Nozzle pose at emission time
        const float2 origin  = {params.origin.x + d_origin.x * s, params.origin.y + d_origin.y * s};
        float2 dir           = {params.dir.x + d_dir.x * s, params.dir.y + d_dir.y * s};
        const float inv_len  = rsqrtf(dir.x * dir.x + dir.y * dir.y); // snap handling prevents blow-up
        dir.x               *= inv_len;
        dir.y               *= inv_len;

        // Rotate into scene frame: pos = origin + d * dir + t * perp, perp = (-dir.y, dir.x)
        float2 pos = {origin.x + d * dir.x - t * dir.y, origin.y + d * dir.y + t * dir.x};
        float2 vel = {params.speed * dir.x + v_nozzle.x, params.speed * dir.y + v_nozzle.y};

        // Ballistic correction
        pos.y += 0.5f * GRAVITY * tau * tau;
        vel.y += GRAVITY * tau;

        // Destination chunk + chunk-local position
        const int2 scene_chunk = {(int32_t)floorf(pos.x / CHUNK_W), (int32_t)floorf(pos.y / CHUNK_W)};
        const float2 local     = {
            fminf(fmaxf(pos.x - (float)scene_chunk.x * CHUNK_W, 0.f), LOCAL_MAX),
            fminf(fmaxf(pos.y - (float)scene_chunk.y * CHUNK_W, 0.f), LOCAL_MAX)
        };
        const int2 chunk = {
            unwrapX<IMP_X_CHUNKS>(scene_chunk.x, c_torus),
            unwrapY<IMP_Y_CHUNKS>(scene_chunk.y, c_torus)
        };
        if (chunk.x < 0 || chunk.x >= IMP_X_CHUNKS || chunk.y < 0 || chunk.y >= IMP_Y_CHUNKS) { continue; }
        const int32_t chunk_num = chunk.x + chunk.y * IMP_X_CHUNKS;

        // Claim a resident slot
        const int32_t slot = atomicAdd(&chunk_pop[chunk_num], 1);
        if (slot >= RESIDENT_CAP) { continue; } // dropped; pop is clamped by the next reader
        const int32_t idx = chunk_num * IMP_CHUNK_CAP + slot;

        pos_x[idx] = local.x;
        pos_y[idx] = local.y;
        vel_x[idx] = vel.x;
        vel_y[idx] = vel.y;
        C_11[idx]  = 0.f;
        C_12[idx]  = 0.f;
        C_21[idx]  = 0.f;
        C_22[idx]  = 0.f;
    }
}
// ===== Graph Instantiation ================================================================

void eng::instantiateImpMPMGraph(
    GraphEnv& g,
    ImpMPMArena& imp,
    DiagnosticsArena& diag
)
{ // clang-format off
    auto flip = [](bool& x) { x = !x; };
    static_assert(
        ((IMP_SUBSTEPS * OUTER_ITERS) & 1) == 0,
        "The pingpong buffer requires that at least one of IMP_SUBSTEPS and OUTER_ITERS be even"
    );

    CUDACHECK(cudaStreamCreateWithPriority(&g.stream, cudaStreamNonBlocking, g.priority));
    CUDACHECK(cudaEventCreateWithFlags(&g.tick_done, cudaEventDisableTiming));
    CUDACHECK(cudaEventCreate(&g.t0));
    CUDACHECK(cudaEventCreate(&g.t1));
    CUDACHECK(cudaStreamSynchronize(g.stream));

    constexpr dim3 grid = dim3(IMP_X_CHUNKS, IMP_Y_CHUNKS);
    // Emitter
    constexpr dim3 emit_block = dim3(EMIT_BLOCKSIZE);
    constexpr dim3 emit_grid  = dim3(EMITTER_CAP);
    // Core implicit MPM
    constexpr dim3 p2g_block   = dim3(P2G_BLOCKSIZE);
    constexpr dim3 merge_block = dim3(MERGE_BLOCKSIZE);
    constexpr dim3 merge_grid  = dim3(MERGE_GRIDSIZE);
    constexpr dim3 grid_block  = dim3(GRID_BLOCKSIZE);
    constexpr dim3 iter_block  = dim3(ITER_BLOCKSIZE);
    constexpr dim3 proj_block  = dim3(PROJ_BLOCKSIZE);
    constexpr dim3 g2p_block   = dim3(G2P_BLOCKSIZE);
    constexpr dim3 out_block   = dim3(OUT_BLOCKSIZE);
    // Coarse correction
    constexpr dim3 rstr_block     = dim3(RESTRICT_BLOCKSIZE);
    const int32_t solve_blocksize = 2 << (31 - __lzcnt((uint32_t)IMP_NUM_CHUNKS));
    const dim3 solve_block        = dim3((solve_blocksize <= 1024) ? solve_blocksize : 1024);
    constexpr dim3 corr_block     = dim3(CORR_BLOCKSIZE);
    // Diagnostics
    constexpr dim3 bulk_diag_block = dim3(diag::BULK_DIAG_BLOCKSIZE);
    constexpr dim3 iter_diag_block = dim3(diag::ITER_DIAG_BLOCKSIZE);
    constexpr dim3 ss_diag_block   = dim3(diag::SS_DIAG_BLOCKSIZE);

    CUDACHECK(cudaGraphCreate(&g.graph, 0));

    // Timer start
    cudaGraphNode_t start{};
    CUDACHECK(cudaGraphAddEventRecordNode(&start, g.graph, nullptr, 0, g.t0));
    // Emitter
    cudaGraphNode_t prev = addMemcpyNode(g.graph, {start}, imp.emit_params, imp.h_emit_params.ptr, EMITTER_CAP, 
                                         cudaMemcpyHostToDevice);
    prev = addKernelNode(g.graph, {prev}, emitterKernel, emit_block, emit_grid, 0, imp.pos_x, 
                                         imp.pos_y, imp.vel_x, imp.vel_y, imp.C_11, imp.C_12, imp.C_21, imp.C_22, 
                                         imp.chunk_pop, imp.emit_params, imp.emit_state);

    bool pp = 0;
    for (int32_t s = 0; s < IMP_SUBSTEPS; ++s) {
        // Particle to grid
        prev = addKernelNode(g.graph, {prev}, impP2GKernel, p2g_block, grid, 0,
                             imp.chunk_pop, imp.migrant_pop, imp.chunk_status, imp.u_vel, imp.u_mass, imp.v_vel,
                             imp.v_mass, imp.pos_x, imp.pos_y, imp.vel_x, imp.vel_y,
                             imp.C_11, imp.C_12, imp.C_21, imp.C_22);

        // Halo merge
        prev = addKernelNode(g.graph, {prev}, haloMergeKernel, merge_block, merge_grid, 0,
                             imp.u_vel, imp.u_mass, imp.v_vel, imp.v_mass, imp.chunk_status);

        // Grid work
        prev = addKernelNode(g.graph, {prev}, impGridKernel, grid_block, grid, 0,
                             imp.chunk_pop, imp.migrant_pop, imp.cell_type, imp.fluid_status, imp.b, imp.p_hat[pp],
                             imp.u_vel, imp.v_vel, imp.u_mass, imp.v_mass, imp.chunk_status, diag.peak_migs,
                             diag.peak_residents);

        // Pressure solve outer iterations
        for (int32_t i = 0; i < OUTER_ITERS; ++i) {
#pragma warning(push)
#pragma warning(disable : 4127)
            if ((COARSE_MODE == Coarse::ALWAYS) || 
                (COARSE_MODE == Coarse::FIRST && i == 0)) { 
#pragma warning(pop)              
                // Coarse restrict
                auto restrictKernel = (i == 0) ? coarseRestrictKernel<true> : coarseRestrictKernel<false>;
                prev = addKernelNode(g.graph, {prev}, restrictKernel, rstr_block, grid, 0,
                                     imp.dgnl, imp.rhs, imp.sx, imp.sy, imp.chunk_status, imp.fluid_status, imp.cell_type,
                                     imp.p_hat[pp], imp.b);

                // Cloarse solve
                prev = addKernelNode(g.graph, {prev}, coarseSolveKernel, solve_block, dim3(1), 0,
                                     imp.e, imp.dgnl, imp.rhs, imp.sx, imp.sy);

                // Coarse correct
                prev = addKernelNode(g.graph, {prev}, coarseCorrectKernel, corr_block, grid, 0,
                                     imp.p_hat[pp], imp.e, imp.cell_type);
            }

            // Tier 3 outer iteration diagnostics
            if (diag.getMode() >= DiagMode::TIER_3) {
                prev = addKernelNode(g.graph, {prev}, diag::iterDiagnosticsKernel, iter_diag_block, grid, 0,
                                     i, s, diag.body_r2_sum, diag.body_r_max, diag.seam_r2_sum, diag.seam_r_max,
                                     imp.p_hat[pp], imp.b, imp.cell_type, imp.chunk_status, imp.fluid_status);
            }

            // Inner iterations
            prev = addKernelNode(g.graph, {prev}, iterKernel, iter_block, grid, 0,
                                 imp.p_hat[!pp], imp.p_hat[pp], imp.b, imp.cell_type, imp.chunk_status,
                                 imp.fluid_status);
            flip(pp);
        }
        // Grid velocity projection
        prev = addKernelNode(g.graph, {prev}, projectionKernel, proj_block, grid, 0,
                             imp.u_vel, imp.v_vel, imp.p_hat[pp], imp.cell_type, imp.chunk_status, imp.fluid_status);

        // Tier 3 substep diagnostics
        if (diag.getMode() >= DiagMode::TIER_3) {
            prev = addKernelNode(g.graph, {prev}, diag::substepDiagnosticsKernel, ss_diag_block, grid, 0,
                                 s, diag.body_r2_sum, diag.body_r_max, diag.body_b2_sum, diag.body_proj_err2_sum,
                                 diag.body_proj_err_max, diag.body_fluid_count, diag.seam_r2_sum, diag.seam_r_max,
                                 diag.seam_b2_sum, diag.seam_proj_err2_sum, diag.seam_proj_err_max,
                                 diag.seam_fluid_count, imp.chunk_status, imp.fluid_status, imp.cell_type,
                                 imp.p_hat[pp], imp.b, imp.u_vel, imp.v_vel, imp.u_mass, imp.v_mass);
        }
        // Grid to particle
        prev = addKernelNode(g.graph, {prev}, impG2PKernel, g2p_block, grid, 0,
                             imp.chunk_pop, imp.migrant_pop, imp.pos_x, imp.pos_y, imp.vel_x, imp.vel_y, imp.C_11,
                             imp.C_12, imp.C_21, imp.C_22, imp.u_vel, imp.v_vel, imp.chunk_status, diag.clamped_vel,
                             diag.clamped_pos);
    }
    // Tick output
    prev = addKernelNode(g.graph, {prev}, impOutputKernel, out_block, grid, 0,
                         imp.chunk_status, imp.pos_x, imp.pos_y, imp.vel_x, imp.vel_y, imp.chunk_pop, 
                         imp.migrant_pop, diag.chunk_status, diag.chunk_pop);

    // Timer end
    cudaGraphNode_t end{};
    CUDACHECK(cudaGraphAddEventRecordNode(&end, g.graph, &prev, 1, g.t1));

    // Tier 2 diagnostics
    if (diag.getMode() >= DiagMode::TIER_2) {
        end = addKernelNode(g.graph, {end}, diag::bulkDiagnosticsKernel, bulk_diag_block, grid, 0,
                            diag.fld_count, diag.fill_frac_sum, diag.fill_frac_sum_sq, diag.fill_frac_max,
                            diag.pressure_sum, diag.pressure_min, diag.pressure_max, diag.KE, diag.max_speed,
                            imp.chunk_pop, imp.migrant_pop, imp.chunk_status, imp.fluid_status, imp.cell_type,
                            imp.u_mass, imp.v_mass, imp.p_hat[pp], imp.vel_x, imp.vel_y);
    }
    // Upload diagnostics data to host
    diag.deviceToHostNode(g, {end}); // Tier-conditional uploading

    CUDACHECK(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0));
} // clang-format on

constexpr int32_t p2g         = IMP_SUBSTEPS;
constexpr int32_t merge       = IMP_SUBSTEPS;
constexpr int32_t grd         = IMP_SUBSTEPS;
constexpr int32_t iter        = OUTER_ITERS * IMP_SUBSTEPS;
constexpr int32_t proj        = IMP_SUBSTEPS;
constexpr int32_t g2p         = IMP_SUBSTEPS;
constexpr int32_t out         = 1;
constexpr int32_t NUM_KERNELS = p2g + merge + grd + iter + proj + g2p + out;

SimPresets __host__ eng::getPresets()
{
    SimPresets presets{};
    presets.x_chunks     = IMP_X_CHUNKS;
    presets.y_chunks     = IMP_Y_CHUNKS;
    presets.substeps     = IMP_SUBSTEPS;
    presets.outer_iters  = OUTER_ITERS;
    presets.inner_iters  = INNER_ITERS;
    presets.N            = INNER_GRID_WIDTH;
    presets.kernels      = NUM_KERNELS;
    presets.dx           = DX;
    presets.dt           = DT;
    presets.gravity      = GRAVITY;
    presets.nu           = NU;
    presets.friction     = FRICTION;
    presets.beta         = BETA;
    presets.omega        = OMEGA;
    presets.fluid_thresh = FLUID_THRESH;
    presets.projected    = PROJECTED;

    return presets;
}