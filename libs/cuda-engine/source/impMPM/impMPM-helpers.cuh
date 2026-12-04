
// ===== P2GKernel ===========================================================================

__device__ __forceinline__ float gridCoord(float x) { return x * INV_DX + (float)HALO; }

__device__ __forceinline__ void
P2G(Fixed* s_u_vel,
    Fixed* s_u_mass,
    Fixed* s_v_vel,
    Fixed* s_v_mass,
    const float2 pos,
    const float2 vel,
    const float4 C)
{
#pragma unroll
    for (int32_t axis = 0; axis <= 1; ++axis) {
        const float gx   = gridCoord(pos.x) - (axis ? 0.f : 0.5f);
        const int32_t bx = (int32_t)floorf(gx - 0.5f);
        const float fx   = gx - (float)bx;

        float wx[3];
        wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
        wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
        wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);

        const float gy   = gridCoord(pos.y) - (axis ? 0.5f : 0.f);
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
                const float w      = wx[i] * wy[j];
                const float2 dpos  = {((float)i - fx) * DX, ((float)j - fy) * DX};
                const float d_x    = dpos.x * (axis ? C.x : C.z);
                const float d_y    = dpos.y * (axis ? C.y : C.w);
                const float affine = d_x + d_y;
                if (axis) {
                    // Fixed point casting for determinism and to circumvent Pascal's slow float add
                    // atomics
                    const int32_t fixed_mom  = __float2int_rn(F2I_MOM_CAST * (w * MASS * (vel.x + affine)));
                    const int32_t fixed_mass = __float2int_rn(F2I_MASS_CAST * w * MASS);
                    const int32_t cell       = (bx + i) + (by + j) * U_GRID_WIDTH;
                    atomicAdd(&s_u_vel[cell], fixed_mom);
                    atomicAdd(&s_u_mass[cell], fixed_mass);
                } else {
                    const int32_t fixed_mom  = __float2int_rn(F2I_MOM_CAST * (w * MASS * (vel.y + affine)));
                    const int32_t fixed_mass = __float2int_rn(F2I_MASS_CAST * w * MASS);
                    int32_t cell             = (bx + i) + (by + j) * V_GRID_WIDTH;
                    atomicAdd(&s_v_vel[cell], fixed_mom);
                    atomicAdd(&s_v_mass[cell], fixed_mass);
                }
            }
        }
    }
}

// ===== haloMergeKernel =====================================================================

__device__ __forceinline__ int2 getChunkNbr(
    int2 chunk, // (X, Y) coords in 2D memory/toroidal space
    int2 nbr    // (X, Y) coords relative to chunk
)
{
    const int32_t lx = wrapX<IMP_X_CHUNKS>(chunk.x, c_torus) + nbr.x;
    const int32_t ly = wrapY<IMP_Y_CHUNKS>(chunk.y, c_torus) + nbr.y;
    if (lx < 0 || lx >= IMP_X_CHUNKS || ly < 0 || ly >= IMP_Y_CHUNKS) { return {-1, -1}; }
    const int32_t dst_x = unwrapX<IMP_X_CHUNKS>(lx, c_torus);
    const int32_t dst_y = unwrapY<IMP_Y_CHUNKS>(ly, c_torus);
    return {dst_x, dst_y};
}

// Finds the global indices of my neighbour's halo cell u and v faces that corresponds to my cell. Returns the
// neighbour's {u index, v index, chunk number}, or {-1, -1, -1} if neighbour is OOB.
__device__ __forceinline__ int3 neighbourHaloIndex(
    int2 cell, // (x,y) of my assigned grid cell
    int2 nbr,  // (x,y) of my target neighbour relative to my chunk - i.e. x, y in the interval [-1, 1]
    int2 chunk // (x,y) of my chunk in toroidal/storage coordinate space
)
{
    const int2 dst = getChunkNbr(chunk, nbr);
    if (dst.x == -1) { return {-1, -1, -1}; }
    const int32_t halo_x = cell.x - INNER_GRID_WIDTH * nbr.x;
    const int32_t halo_y = cell.y - INNER_GRID_WIDTH * nbr.y;
    const int32_t base   = (dst.x + dst.y * IMP_X_CHUNKS) * FACE_GRID_SIZE;
    const bool u_bad     = ((nbr.y == -1) && (cell.y == 2 * HALO)) || (dst.x < 0);
    const bool v_bad     = ((nbr.x == -1) && (cell.x == 2 * HALO)) || (dst.y < 0);
    const int32_t u_idx  = u_bad ? -1 : base + halo_x + halo_y * U_GRID_WIDTH;
    const int32_t v_idx  = v_bad ? -1 : base + halo_x + halo_y * V_GRID_WIDTH;
    return {u_idx, v_idx, dst.x + dst.y * IMP_X_CHUNKS};
}

// ===== gridKernel ==========================================================================

__device__ __forceinline__ float getb(
    const int32_t i,
    const int32_t j,
    const float rho,
    const float* __restrict__ u_vel,
    const float* __restrict__ v_vel
)
{
    constexpr inline auto uIdx = [](int32_t i, int32_t j) { return getFlatIdx<U_GRID_WIDTH>(i, j); };
    constexpr inline auto vIdx = [](int32_t i, int32_t j) { return getFlatIdx<V_GRID_WIDTH>(i, j); };

    const float u_vel_lo   = u_vel[uIdx(i, j)];
    const float u_vel_hi   = u_vel[uIdx(i + 1, j)];
    const float v_vel_lo   = v_vel[vIdx(i, j)];
    const float v_vel_hi   = v_vel[vIdx(i, j + 1)];
    const float div        = (u_vel_hi - u_vel_lo + v_vel_hi - v_vel_lo) * INV_DX;
    constexpr float inv_dt = 1.f / DT;
    const float tgt_div    = BETA * fmaxf(rho * INV_RHO_0 - 1, MIN_TGT_DIV) * inv_dt;
    return DX * DX * (tgt_div - div);
}

// ===== iterKernel ==========================================================================

constexpr __device__ float getInvDiag(const uint8_t diagonal)
{
    return (diagonal == 4u) ? 0.25f :
           (diagonal == 3u) ? 1.f / 3.f :
           (diagonal == 2u) ? 0.5f :
                              (float)diagonal;
}

__device__ __forceinline__ void gaussSeidelPass(
    float* s_press,
    const uint8_t* s_diagonal,
    const float* s_wb,
    const float* s_nbr_press,
    const int32_t i,
    const int32_t j
)
{
    constexpr auto colourIdx = [](int32_t i, int32_t j) { return (i + j * CELL_GRID_WIDTH) >> 1; };

    const int32_t cell = colourIdx(i, j);

    const float left       = s_nbr_press[colourIdx(i - 1, j)];
    const float right      = s_nbr_press[colourIdx(i + 1, j)];
    const float up         = s_nbr_press[colourIdx(i, j - 1)];
    const float down       = s_nbr_press[colourIdx(i, j + 1)];
    const uint8_t diagonal = s_diagonal[cell];
    const float self       = s_press[cell];
    const float wb         = s_wb[cell];

    const float sum      = up + down + left + right;
    const float inv_diag = getInvDiag(diagonal);
    const float w        = OMEGA * inv_diag;

    if constexpr (OMEGA == 1) {
        s_press[cell] = fmaf(w, sum, wb); // w * (b + sum): no self term if 1 - omega = 0
    } else {
        s_press[cell] = fmaf(1.f - OMEGA, self, fmaf(w, sum, wb)); // (w * b + (1 - omega) * p + w * sum)
    }
}

// ===== G2PKernel ==========================================================================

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
    const float* __restrict__ s_v_face)
{
    float vel[2]{0};
#pragma unroll
    for (int32_t axis = 0; axis <= 1; ++axis) {
        const float gx   = gridCoord(pos[0]) - (axis ? 0.f : 0.5f);
        const int32_t bx = (int32_t)floorf(gx - 0.5f);
        const float fx   = gx - (float)bx;

        float wx[3];
        wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
        wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
        wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);

        const float gy   = gridCoord(pos[1]) - (axis ? 0.5f : 0.f);
        const int32_t by = (int32_t)floorf(gy - 0.5f);
        const float fy   = gy - (float)by;

        float wy[3];
        wy[0] = 0.5f * (1.5f - fy) * (1.5f - fy);
        wy[1] = 0.75f - (fy - 1.0f) * (fy - 1.0f);
        wy[2] = 0.5f * (fy - 0.5f) * (fy - 0.5f);
        float B[2]{0};
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float w       = wx[i] * wy[j];
                const float2 dpos   = {((float)i - fx) * DX, ((float)j - fy) * DX};
                const int32_t f_idx = (bx + i) + (by + j) * (axis ? U_GRID_WIDTH : V_GRID_WIDTH);
                float f_cell_vel;
                if (axis) {
                    f_cell_vel = s_u_face[f_idx];
                } else {
                    f_cell_vel = s_v_face[f_idx];
                }
                const float wv  = w * f_cell_vel;
                vel[1 - axis]  += wv;
                B[0]           += wv * dpos.x;
                B[1]           += wv * dpos.y;
            }
        }
        constexpr float s = 4.f * INV_DX * INV_DX;
        if (axis) {
            C_11[idx] = s * B[0];
            C_12[idx] = s * B[1];
        } else {
            C_21[idx] = s * B[0];
            C_22[idx] = s * B[1];
        }
    }
    bool v_clamped        = false; // Diagnostics
    const float sqr_speed = vel[0] * vel[0] + vel[1] * vel[1];
    if (sqr_speed > VEL_MAX * VEL_MAX) {
        v_clamped      = true;
        const float s  = VEL_MAX * rsqrtf(sqr_speed);
        vel[0]        *= s;
        vel[1]        *= s;
    }
    pos[0]     += vel[0] * DT;
    pos[1]     += vel[1] * DT;
    vel_x[idx]  = vel[0];
    vel_y[idx]  = vel[1];
    return v_clamped;
}

__device__ __forceinline__ void logMigrants(
    const int32_t point,
    int32_t* __restrict__ s_mig_count,
    int16_t* __restrict__ s_mig_list,
    int32_t x_zone,
    int32_t y_zone,
    float* __restrict__ p_x,
    float* __restrict__ p_y,
    // Diagnostics fields
    int32_t& p_clamped
)
{
    // Clamp OOB particles to the current chunk bounds
    const int32_t wx = wrapX<IMP_X_CHUNKS>((int32_t)blockIdx.x, c_torus) + x_zone - 1;
    if (wx < 0 || wx >= IMP_X_CHUNKS) {
        ++p_clamped;
        *p_x   = x_zone ? CHUNK_UB : 0.f;
        x_zone = 1;
    }
    const int32_t wy = wrapY<IMP_Y_CHUNKS>((int32_t)blockIdx.y, c_torus) + y_zone - 1;
    if (wy < 0 || wy >= IMP_Y_CHUNKS) {
        p_clamped += 2;
        *p_y       = y_zone ? CHUNK_UB : 0.f;
        y_zone     = 1;
    }

    const Bitmask x_lo     = __ballot_sync(0xFFFFFFFF, x_zone == 0);
    const Bitmask x_hi     = __ballot_sync(0xFFFFFFFF, x_zone == 2);
    const Bitmask y_lo     = __ballot_sync(0xFFFFFFFF, y_zone == 0);
    const Bitmask y_hi     = __ballot_sync(0xFFFFFFFF, y_zone == 2);
    const Bitmask x_group  = (x_zone == 0) ? x_lo : (x_zone == 2) ? x_hi : ~(x_lo | x_hi);
    const Bitmask y_group  = (y_zone == 0) ? y_lo : (y_zone == 2) ? y_hi : ~(y_lo | y_hi);
    const Bitmask my_group = x_group & y_group;

    const int32_t lane   = threadIdx.x & (warpSize - 1);
    const int32_t leader = __ffs(my_group) - 1;
    const int32_t dst    = x_zone + y_zone * 3;
    int32_t slot         = 0;
    if (lane == leader && dst != 4) { slot = atomicAdd(&s_mig_count[dst], __popc(my_group)); }
    slot = __shfl_sync(0xFFFFFFFF, slot, leader) + __popc(my_group & ((1u << lane) - 1u));

    if (x_zone != 1 || y_zone != 1) {
        const bool ordinal = (x_zone != 1 && y_zone != 1);
        const int32_t cap  = ordinal ? MPC : MPC * INNER_GRID_WIDTH;
        // The 4 cardinal destinations first, then the 4 ordinals:
        const int32_t mig_base = ordinal ? 4 * MPC * INNER_GRID_WIDTH + ((dst >> 1u) - (dst > 4)) * MPC :
                                           ((dst - 1) >> 1) * MPC * INNER_GRID_WIDTH;
        if (slot < cap) {
            s_mig_list[mig_base + slot] = point;
        } else { // Clamp to chunk if capacity exceeded for that direction and deduct from count
            if (x_zone != 1) { *p_x = (x_zone == 0) ? 0.f : CHUNK_UB; }
            if (y_zone != 1) { *p_y = (y_zone == 0) ? 0.f : CHUNK_UB; }
            atomicAdd(&s_mig_count[dst], -1);
        }
    }
}

__device__ __forceinline__ void generateTailBitmask(
    Bitmask* __restrict__ s_tail_mask,
    int32_t* __restrict__ s_hole_ctr,
    int16_t* __restrict__ s_hole,
    const int32_t num_points,
    const int32_t tot,
    const int16_t* s_mig_list
)
{
#pragma unroll
    for (int32_t m = 0; m < MPT; ++m) {
        const int32_t mig = threadIdx.x + m * G2P_BLOCKSIZE;
        int32_t migrant   = -1;
        if (mig < MIGRANT_CAP) { migrant = (int32_t)s_mig_list[mig]; }

        const int32_t tail_idx = migrant - (num_points - tot);
        if (migrant > -1 && tail_idx >= 0) {
            const int32_t bit  = tail_idx & 31;
            const int32_t mask = tail_idx >> 5;
            atomicOr(&s_tail_mask[mask], 1u << bit);
        }

        const bool hole         = (migrant >= 0) && (migrant < num_points - tot);
        const Bitmask hole_mask = __ballot_sync(0xFFFFFFFF, hole);
        int32_t offset          = 0;
        const int32_t lane      = threadIdx.x & 31;
        if (lane == 0) { offset = atomicAdd(s_hole_ctr, __popc(hole_mask)); }

        const Bitmask lanes_below = ((1u << lane) - 1u);
        const Bitmask holes_below = hole_mask & lanes_below;
        const int32_t rank        = __popc(holes_below);
        offset                    = __shfl_sync(0xFFFFFFFF, offset, 0);
        if (mig < MIGRANT_CAP) { s_hole[mig] = hole ? rank + offset : -1; }
    }
}

__device__ __forceinline__ int32_t tailPrefSum(const Bitmask tail_mask)
{
    const int32_t lane = threadIdx.x & 31;
    int32_t pref       = __popc(tail_mask);
#pragma unroll
    for (int32_t i = 1; i < 32; i <<= 1) {
        const int32_t tail_other  = __shfl_up_sync(0xFFFFFFFF, pref, i);
        const bool valid_other    = (lane - i >= 0);
        pref                     += valid_other ? tail_other : 0;
    }
    return pref - __popc(tail_mask);
}

__device__ __forceinline__ void matchHolesToRemainers(
    int16_t* __restrict__ s_rem_list,
    const Bitmask tail_mask,
    const int32_t pref,
    const int32_t tot,
    const int32_t num_points
)
{
#pragma unroll
    for (int32_t r = 0; r < MPT; ++r) {
        const int32_t rem = threadIdx.x + r * G2P_BLOCKSIZE;
        const int32_t bit = rem & 31u;
        static_assert((G2P_BLOCKSIZE & 31) == 0, "bit must coincide with lane");
        const int32_t mask        = rem >> 5;
        const Bitmask my_mask     = __shfl_sync(0xFFFFFFFF, tail_mask, mask);
        const int32_t my_pref     = __shfl_sync(0xFFFFFFFF, pref, mask);
        const int32_t lanes_below = ((1u << bit) - 1u);
        const int32_t migs_below  = my_mask & lanes_below;
        const int32_t tail_migs   = my_pref + __popc(migs_below);
        const int32_t rem_idx     = rem - tail_migs;
        const bool valid_slot     = !(my_mask & (1u << bit));
        if (rem < tot && valid_slot) { s_rem_list[rem_idx] = rem + num_points - tot; }
    }
}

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
)
{
    float p_pos_x = pos_x[src_idx];
    float p_pos_y = pos_y[src_idx];
    float p_vel_x = vel_x[src_idx];
    float p_vel_y = vel_y[src_idx];
    float p_C_11  = C_11[src_idx];
    float p_C_12  = C_12[src_idx];
    float p_C_21  = C_21[src_idx];
    float p_C_22  = C_22[src_idx];

    pos_x[dst_idx] = p_pos_x;
    pos_y[dst_idx] = p_pos_y;
    vel_x[dst_idx] = p_vel_x;
    vel_y[dst_idx] = p_vel_y;
    C_11[dst_idx]  = p_C_11;
    C_12[dst_idx]  = p_C_12;
    C_21[dst_idx]  = p_C_21;
    C_22[dst_idx]  = p_C_22;
}

// ===== General ==================================================================================

__device__ __forceinline__ void buildNbrTable(
    const int2 chunk,
    const int8_t* __restrict__ chunk_status,
    const bool* __restrict__ fluid_status,
    int8_t* s_nbr_status,
    int32_t* s_nbr_base
)
{
    const int32_t tid = threadIdx.x;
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
}

template <int32_t BLOCKSIZE>
__device__ __forceinline__ void gatherPressureStencil(
    const float* __restrict__ p_hat,
    const uint8_t* __restrict__ cell_type,
    const int8_t* s_nbr_status,
    const int32_t* s_nbr_base,
    uint8_t* s_type,
    float* s_press
)
{
    constexpr int32_t CELLS_PER_THREAD = (CELL_GRID_SIZE + BLOCKSIZE - 1) / BLOCKSIZE;
    constexpr int32_t N                = INNER_GRID_WIDTH;
    const int32_t tid                  = threadIdx.x;

    uint8_t my_type[CELLS_PER_THREAD];
    float my_press[CELLS_PER_THREAD]{};
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) { my_type[c] = AIR; }

    int32_t i = tid % CELL_GRID_WIDTH;
    int32_t j = tid / CELL_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        if (j >= CELL_GRID_WIDTH) { break; }
        const bool i_bound  = i < HALO || i >= HALO + N;
        const bool j_bound  = j < HALO || j >= HALO + N;
        const int32_t i_nbr = !i_bound ? 0 : (i < HALO) ? -1 : 1;
        const int32_t j_nbr = !j_bound ? 0 : (j < HALO) ? -1 : 1;
        const int32_t idx   = (i_nbr + 1) + (j_nbr + 1) * 3;
        const int8_t stat   = s_nbr_status[idx];
        const int32_t base  = s_nbr_base[idx];

        if (i_nbr * j_nbr == 0) { // Halo corners are never in a 5-point stencil
            if (stat > 0) {
                const int32_t cell = (i - N * i_nbr) + (j - N * j_nbr) * CELL_GRID_WIDTH;
                my_press[c]        = p_hat[cell + base];
                my_type[c]         = cell_type[cell + base];
            } else if (stat == -1) {
                my_type[c] = SOLID; // World wall, matching the grid kernel and projection
            }
        }
        indexStep2D<BLOCKSIZE, CELL_GRID_WIDTH>(i, j);
    }

    i = tid % CELL_GRID_WIDTH;
    j = tid / CELL_GRID_WIDTH;
#pragma unroll
    for (int32_t c = 0; c < CELLS_PER_THREAD; ++c) {
        const int32_t cell = i + j * CELL_GRID_WIDTH;
        if (cell >= CELL_GRID_SIZE) { break; }
        const uint8_t type = my_type[c] & 0xF;
        s_type[cell]       = type;
        s_press[cell]      = (type == FLUID) ? my_press[c] : 0.f;
        indexStep2D<BLOCKSIZE, CELL_GRID_WIDTH>(i, j);
    }
}

__device__ __forceinline__ float residualAt(
    const uint8_t* s_type,
    const float* s_press,
    int32_t c_i,
    int32_t c_j,
    float b_c
)
{
    constexpr auto cellIdx = [](int32_t i, int32_t j) { return getFlatIdx<CELL_GRID_WIDTH>(i, j); };

    const float p_c  = s_press[cellIdx(c_i, c_j)];
    float Ap         = 0.f;
    Ap              += faceCoeff(s_type, c_i, c_j, c_i - 1, c_j) * (p_c - s_press[cellIdx(c_i - 1, c_j)]);
    Ap              += faceCoeff(s_type, c_i, c_j, c_i, c_j - 1) * (p_c - s_press[cellIdx(c_i, c_j - 1)]);
    Ap              += faceCoeff(s_type, c_i, c_j, c_i, c_j + 1) * (p_c - s_press[cellIdx(c_i, c_j + 1)]);
    Ap              += faceCoeff(s_type, c_i, c_j, c_i + 1, c_j) * (p_c - s_press[cellIdx(c_i + 1, c_j)]);
    return b_c - Ap;
}

__device__ __forceinline__ float faceCoeff(
    const uint8_t* s_type,
    int32_t c_i, // Forward compatibility signature: does nothing currently.
    int32_t c_j, // Forward compatibility signature: does nothing currently.
    int32_t n_i,
    int32_t n_j
)
{
    (void)c_i;
    (void)c_j;
    return (s_type[getFlatIdx<CELL_GRID_WIDTH>(n_i, n_j)] == SOLID) ? 0.f : 1.f;
}

template <
    int32_t WARPS,
    typename T,
    typename Op>
__device__ __forceinline__ T blockReduce(
    T v,
    T* s_scratch,
    Op op
)
{
    static_assert(WARPS <= 32, "Block reduction assumes warp 0 can hold every warp's partial");
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) { v = op(v, __shfl_down_sync(0xFFFFFFFFu, v, off)); }
    if (lane == 0) { s_scratch[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        v = (lane < WARPS) ? s_scratch[lane] : T(0);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) { v = op(v, __shfl_down_sync(0xFFFFFFFFu, v, off)); }
    }
    __syncthreads(); // s_scratch is free for the next call
    return v;
}