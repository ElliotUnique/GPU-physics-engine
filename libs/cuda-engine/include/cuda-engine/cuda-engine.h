#pragma once

// Standard libs
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <vector>

// CUDA libs
#include <cuda_runtime_api.h>
#include <vector_types.h>

// My libs
#include "common/umbrella.h"

namespace eng
{
constexpr bool RECORDING = false;
// ===== PBF Data Constants =======================================================
// Program
constexpr int32_t PBF_SUBSTEPS = 20;
constexpr int32_t PBF_ITERS    = 2;
constexpr bool DENSITY_DIAG    = false;
constexpr int32_t DIAG_STAGES  = PBF_ITERS + 1;
// Scene layout
constexpr int32_t PBF_X_CHUNKS  = 16;
constexpr int32_t PBF_Y_CHUNKS  = 8;
constexpr float PBF_CHUNK_DIM   = 32;
constexpr size_t PBF_NUM_CHUNKS = PBF_X_CHUNKS * PBF_Y_CHUNKS;
constexpr size_t PBF_CHUNK_CAP  = 128 * 12;
// Chunk grid
constexpr int32_t PBF_GRID_DIM   = 16; // In cells widths/heights
constexpr int32_t PBF_CELL_DIM   = 2;  // In atom diameters
constexpr int32_t CELL_SLOTS     = 8;
constexpr int32_t PBF_MIG_CAP    = 320;
constexpr int32_t PBF_GRID_SIZE  = PBF_GRID_DIM * PBF_GRID_DIM; // 256 sort cells per chunk
constexpr int32_t PBF_HALO_CELLS = 4 * PBF_GRID_DIM + 4;        // 68: 4 edges + 4 corners of imported cells
constexpr int32_t PBF_HALO_ATOMS = PBF_HALO_CELLS * CELL_SLOTS; // 544: 4 edges + 4 corners of imported atoms
constexpr float COINC_SQR        = 1e-6f;                       // For locked pair disentanglement

// ===== impMPM Data Constants ====================================================
enum class Coarse : int32_t
{
    OFF,
    FIRST,
    ALWAYS
};
constexpr Coarse COARSE_MODE = Coarse::FIRST;
// Program
constexpr int32_t IMP_SUBSTEPS  = 24;
constexpr int32_t OUTER_ITERS   = 2;
constexpr int32_t INNER_ITERS   = 6;
constexpr int32_t COARSE_SWEEPS = 50;
// Scene layout
constexpr int32_t IMP_X_CHUNKS  = 14;
constexpr int32_t IMP_Y_CHUNKS  = 7;
constexpr size_t IMP_NUM_CHUNKS = IMP_X_CHUNKS * IMP_Y_CHUNKS;
// Chunk grid: cells
constexpr int32_t INNER_GRID_WIDTH = 34;
constexpr int32_t IMP_CELL_DIM     = 2;
constexpr float IMP_CHUNK_DIM      = (float)INNER_GRID_WIDTH * IMP_CELL_DIM;
constexpr int32_t INNER_GRID_SIZE  = INNER_GRID_WIDTH * INNER_GRID_WIDTH;
constexpr int32_t PPC              = IMP_CELL_DIM * IMP_CELL_DIM; // Target particles per cell
constexpr int32_t RESIDENT_CAP     = (PPC + 2) * INNER_GRID_SIZE; // Max number of points per chunk
static_assert(
    INNER_GRID_SIZE * PPC <= RESIDENT_CAP,
    "Expected chunk capacity exceeds hard-coded limits (INNER_GRID_SIZE * PPC <= RESIDENT_CAP)"
);
constexpr int32_t HALO = 1; // Base halo thickness. High boundary face halos have thickness HALO + 1
constexpr int32_t CELL_GRID_WIDTH = INNER_GRID_WIDTH + 2; // Includes halo cells
static_assert(CELL_GRID_WIDTH == INNER_GRID_WIDTH + 2 * HALO);
constexpr int32_t CELL_GRID_SIZE = CELL_GRID_WIDTH * CELL_GRID_WIDTH;
static_assert(CELL_GRID_SIZE == CELL_GRID_WIDTH * CELL_GRID_WIDTH);
// Chunk grid: faces
constexpr int32_t U_GRID_WIDTH  = CELL_GRID_WIDTH + 1;
constexpr int32_t U_GRID_HEIGHT = CELL_GRID_WIDTH;
constexpr int32_t V_GRID_WIDTH  = CELL_GRID_WIDTH;
constexpr int32_t V_GRID_HEIGHT = CELL_GRID_WIDTH + 1;
static_assert(U_GRID_WIDTH * U_GRID_HEIGHT == V_GRID_WIDTH * V_GRID_HEIGHT);
constexpr int32_t FACE_GRID_SIZE = U_GRID_WIDTH * U_GRID_HEIGHT;
// Chunk point data
constexpr int32_t mig_margin    = 1;
constexpr int32_t MPC           = PPC + mig_margin; // Migrants per cell (expected upper bound)
constexpr int32_t MIGRANT_CAP   = 4 * MPC * (INNER_GRID_WIDTH + 1);
constexpr int32_t IMP_CHUNK_CAP = RESIDENT_CAP + MIGRANT_CAP;
constexpr int32_t EMITTER_CAP   = 64;

// ===== MPM Data Constants =======================================================
// The explicit MPM solver does not operate on chunked data, and handles the entire scene as a monolith.
// However, the output arena is broken into chunks, and so the explicit MPM solver needs to define chunk
// parameters in order to fill the output arena and interface correctly with the renderer. To do this, it
// borrows the implicit MPM solver's parameters rather than PBF's as it is the more closely related model.

// Program
constexpr int32_t MPM_SUBSTEPS = 30;
// Scene layout
constexpr int32_t MPM_X_CHUNKS  = 8;
constexpr int32_t MPM_Y_CHUNKS  = 4;
constexpr size_t MPM_NUM_CHUNKS = MPM_X_CHUNKS * MPM_Y_CHUNKS;
constexpr int32_t MPM_CELL_DIM  = 2;
constexpr float MPM_CHUNK_DIM   = IMP_CHUNK_DIM;
constexpr int32_t MPM_CHUNK_CAP = RESIDENT_CAP;
constexpr int32_t MPM_SCENE_CAP = MPM_CHUNK_CAP * MPM_NUM_CHUNKS;
constexpr size_t MPM_HALO       = 2;
constexpr size_t MPM_GRID_X     = (size_t)(MPM_X_CHUNKS * INNER_GRID_WIDTH + 2 * MPM_HALO + 1);
constexpr size_t MPM_GRID_Y     = (size_t)(MPM_Y_CHUNKS * INNER_GRID_WIDTH + 2 * MPM_HALO + 1);

// ===== General Structs =========================================================

// Container for objects that define the tick graph runtime
struct GraphEnv
{
    cudaStream_t stream   = nullptr;
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t exec  = nullptr;
    cudaEvent_t tick_done = nullptr;        // cudaEventDisableTiming
    cudaEvent_t t0 = nullptr, t1 = nullptr; // default flags
    CudaStreamPriority priority = 0;

    GraphEnv() = default;
    ~GraphEnv();
    GraphEnv(const GraphEnv&)            = delete;
    GraphEnv& operator=(const GraphEnv&) = delete;
};

template <typename T>
struct HostSpan
{
    T* ptr      = nullptr;
    size_t size = 0;
    T& operator[](size_t i) const { return ptr[i]; }
};
// Base class for device-side arenas
class DeviceArena
{

  public:
    uint8_t* getBase() { return base; }
    size_t getBytes() { return total_bytes; }
    uint8_t* getHostBase() { return h_base; }
    size_t getHostBytes() { return h_total_bytes; }

    DeviceArena()  = default;
    ~DeviceArena() = default;

    DeviceArena(const DeviceArena&)            = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

  protected:
    uint8_t* base      = nullptr;
    size_t cursor      = 0;
    size_t total_bytes = 0;

    uint8_t* h_base      = nullptr; // Pinned memory on host
    size_t h_cursor      = 0;
    size_t h_total_bytes = 0;

    virtual void fields() = 0; // Calls carve() on every buffer so that allocation can be automated
    void build();              // Called only from the child's constructor
    void demolish();

    template <typename T>
    void carve(
        T*& device_ptr,
        size_t count
    )
    {
        // If called in COMPUTE_SANITIZE mode: gives device_ptr its own allocation of [count * sizeof(T)]
        // bytes, then performs a memset. If called in any other compilation mode: before base has been
        // allocated: increments cursor by [count * sizeof(T)] after  base has been allocated: sets device_ptr
        // to [base + cursor], then increments cursor by [count * sizeof(T)], aligned to a multiple of 128
        // bytes
#if COMPUTE_SANITIZER
        CUDACHECK(cudaMalloc((void**)&device_ptr, count * sizeof(T)));
        CUDACHECK(cudaMemset(device_ptr, 0, count * sizeof(T)));
        splits.push_back(device_ptr);
#else
        device_ptr  = base ? (T*)(base + cursor) : nullptr;
        cursor     += alignUp(count * sizeof(T), 128u);
#endif
    }
    template <typename T>
    void carve(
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
        host_span.size = count;
#else
        // The host mirror has its own cursor, so it only spans the fields that have host spans
        if (base) {
            device_ptr     = (T*)(base + cursor);
            host_span.ptr  = (T*)(h_base + h_cursor);
            host_span.size = count;
        }
        cursor   += alignUp(bytes, 128u);
        h_cursor += alignUp(bytes, 128u);
#endif
    }

    // Outputs the nearest multiple of a >= x, where a is power of 2. Used here to pad allocations to 128
    // bytes to match the GPU global memory transaction granularity.
    static constexpr size_t alignUp(
        size_t x,
        size_t a // Must be a power of 2
    )
    { return (x + a - 1) & ~(a - 1); }

#if COMPUTE_SANITIZER
    std::vector<void*> splits; // Sanitizer builds only
    std::vector<void*> h_splits;
#endif
};

// ===== Diagnostics =========================================================

struct SimPresets
{
    int32_t x_chunks;
    int32_t y_chunks;
    int32_t substeps;
    int32_t outer_iters;
    int32_t inner_iters;
    int32_t kernels;
    int32_t resident_cap;
    int32_t migrant_cap;
    int32_t N; // Inner grid width
    float dt;
    float dx;
    float gravity;
    float nu; // Kinematic viscosity
    float friction;
    float beta;
    float omega;
    float fluid_thresh;
    bool projected;
};

SimPresets getPresets();

// Diagnostic data categories:
// - Tier 1 fields are cheap to compute and are provided by the simulation machinery itself. They are always
// produced regardless of whether diagnostics are stored or not, as some fields will be utitlised for live
// analytics at runtime.
// - Tier 2 fields have a measurable impact on performance and/or are higher in volume than tier 1 data. They
// are produced in bulkDiagnosticsKernel which runs at the end of every tick.
// - Tier 3 fields are the most computationally demanding and/or produce extremely large volumes of data.
enum class DiagMode
{
    NONE,   // No files are generated. Tier 1 data is produced but not saved.
    TIER_1, // Data from tier 1 is saved
    TIER_2, // Data from tiers 1 and 2 is collected and saved
    TIER_3  // Data from all three tiers is collected and saved
};

namespace fs = std::filesystem;
class DiagnosticsArena : public DeviceArena
{
    struct FileEnv
    {
        std::ofstream file;
        int32_t head_count = 0;
    };

  public:
    // Device-side data
    // Tier 1
    // per chunk per tick fields:
    int32_t* chunk_status   = nullptr;
    int32_t* chunk_pop      = nullptr;
    int32_t* peak_migs      = nullptr;
    int32_t* peak_residents = nullptr;
    int32_t* clamped_vel    = nullptr; // Counts particles who hit the velocity limit
    int32_t* clamped_pos = nullptr; // Counts particles clamped at the scene wall. X and Y components counted
                                    // separately (first half = X, second half = Y)
    // Tier 2
    // per chunk per tick fields:
    float* KE        = nullptr;
    float* max_speed = nullptr;
    // per row per chunk fields
    int32_t* fld_count      = nullptr; // no. fluid cells
    float* fill_frac_sum    = nullptr;
    float* fill_frac_sum_sq = nullptr;
    float* fill_frac_max    = nullptr;
    float* pressure_sum     = nullptr;
    float* pressure_min     = nullptr;
    float* pressure_max     = nullptr;
    // Tier 3
    // per substep per chunk fields
    float* body_b2_sum        = nullptr;
    float* body_proj_err2_sum = nullptr;
    float* body_proj_err_max  = nullptr;
    int32_t* body_fluid_count = nullptr;
    float* seam_b2_sum        = nullptr;
    float* seam_proj_err2_sum = nullptr;
    float* seam_proj_err_max  = nullptr;
    int32_t* seam_fluid_count = nullptr;
    // per iteration per chunk fields
    float* body_r2_sum = nullptr;
    float* body_r_max  = nullptr;
    float* seam_r2_sum = nullptr;
    float* seam_r_max  = nullptr;

    // Host-side mirror
    HostSpan<int32_t> h_chunk_status{};
    HostSpan<int32_t> h_chunk_pop{};
    HostSpan<int32_t> h_peak_residents{};
    HostSpan<int32_t> h_peak_migs{};
    HostSpan<int32_t> h_clamped_vel{};
    HostSpan<int32_t> h_clamped_pos{};

    HostSpan<float> h_KE{};
    HostSpan<float> h_max_speed{};

    HostSpan<int32_t> h_fluid_count{};
    HostSpan<float> h_fill_frac_sum{};
    HostSpan<float> h_fill_frac_sum_sq{};
    HostSpan<float> h_fill_frac_max{};
    HostSpan<float> h_pressure_sum{};
    HostSpan<float> h_pressure_min{};
    HostSpan<float> h_pressure_max{};

    HostSpan<float> h_body_r2_sum{};
    HostSpan<float> h_body_r_max{};
    HostSpan<float> h_seam_r2_sum{};
    HostSpan<float> h_seam_r_max{};

    HostSpan<float> h_body_b2_sum;
    HostSpan<float> h_body_proj_err2_sum;
    HostSpan<float> h_body_proj_err_max;
    HostSpan<int32_t> h_body_fluid_count;
    HostSpan<float> h_seam_b2_sum;
    HostSpan<float> h_seam_proj_err2_sum;
    HostSpan<float> h_seam_proj_err_max;
    HostSpan<int32_t> h_seam_fluid_count;

    uint64_t tick = 0;
    int2 torus{};

    uint8_t* getBase() { return base; }
    uint8_t* getHostBase() { return h_base; }
    DiagMode getMode() { return mode; }

    void initDiagFiles(const fs::path diag_dir);
    cudaGraphNode_t deviceToHostNode(
        GraphEnv& g,
        std::initializer_list<cudaGraphNode_t> deps
    );
    void saveData(
        const uint64_t current_tick,
        const int2 current_torus
    );

    DiagnosticsArena(DiagMode diag_mode = DiagMode::NONE) { diagBuild(diag_mode); }
    ~DiagnosticsArena() { diagDemolish(); }

  private:
    uint8_t* h_base = nullptr;

    size_t tier_1_byte_range[2]{};
    size_t tier_2_byte_range[2]{};
    size_t tier_3_byte_range[2]{};

    fs::path folder{};
    DiagMode mode; // Specifies which fields are initialised and which files are generated.
    bool initialised = false;
#if COMPUTE_SANITIZER
    std::vector<void*> h_splits;
#endif
    FileEnv json;
    FileEnv iter_csv;
    FileEnv substep_csv;
    FileEnv row_csv;
    FileEnv chunk_csv;
    FileEnv tick_csv;
    FileEnv run_csv;

    void fields();                          // Allocates the fields
    void chunkFields(const int32_t idx);    // Writes to chunk.csv
    void rowFields(const int32_t idx);      // Writes to row.csv
    void iterBodyFields(const int32_t idx); // Writes to iter.csv
    void iterSeamFields(const int32_t idx);
    void substepBodyFields(const int32_t idx); // Writes to substep.csv
    void substepSeamFields(const int32_t idx);
    template <typename T>
    void carve(
        T*& device_ptr,
        HostSpan<T>& host_span,
        size_t count
    );
    template <typename T>
    void logField(
        const T datum,
        const char* header,
        const char* unit,
        FileEnv& dest
    );
    void initFile(
        const fs::path file_name,
        FileEnv& target,
        void (DiagnosticsArena::*fieldLoop)(),
        bool& first
    );
    void chunkLoop();
    void rowLoop();
    void iterLoop();
    void substepLoop();

    void diagBuild(DiagMode diag_mode);
    void diagDemolish();
};

// ===== Tick Output Objects ===========================================

// Arena for the final simulation state of each tick. This is the location of the primary GPU-side interface
// between the simulation and the renderer.
class OutputArena : public DeviceArena
{
  public:
    float2* pos        = nullptr;
    float2* vel        = nullptr;
    int32_t* chunk_pop = nullptr;

    OutputArena(
        size_t num_chunks,
        size_t chunk_cap
    )
        : num_chunks(num_chunks),
          chunk_cap(chunk_cap)
    { build(); };
    ~OutputArena() { demolish(); }

  private:
    void fields();

    size_t num_chunks;
    size_t chunk_cap;
};
// Container for tick output data
struct View
{
    int32_t slot       = -1;
    float2* pos        = nullptr;
    float2* vel        = nullptr;
    int32_t* chunk_pop = nullptr;
    int32_t chunk_cap  = -1;
    int32_t x_chunks   = -1;
    int32_t y_chunks   = -1;
    float chunk_dim    = 0.f;
};
// A storage class for a rotating triple buffer allowing the tick and frame rates to be independent. The
// renderer reads from buffer i % 3 while the engine writes to buffer (i + 1) % 3. Buffer (i + 2) % 3
// serves as a cushion to keep the writer from outrunning the reader.
class OutputBuffer
{
  public:
    void roll();
    View readTarget();
    View writeTarget();

    OutputBuffer(
        const int32_t x_chks,
        const int32_t y_chks,
        const float chk_dim,
        const int32_t chk_cap
    );
    ~OutputBuffer()                              = default;
    OutputBuffer(const OutputBuffer&)            = delete;
    OutputBuffer& operator=(const OutputBuffer&) = delete;

  private:
    View createView(const int32_t s);

    std::atomic<int32_t> read_slot = 0; // Read slot always stays 1 step behind the write slot
    int32_t write_slot             = 1;
    OutputArena buffer[3];
    int32_t x_chunks  = 0; // # chunks along the x-axis
    int32_t y_chunks  = 0; // # chunks along the y-axis
    int32_t chunk_cap = 0;
    float chunk_dim   = 0;
};

// ===== PBF declarations ============================================

struct DensityStats
{
    float sum_compress; // sum of max(C, 0)
    float sum_abs;      // sum of |C|
    uint32_t max_bits;  // float bits of max(C, 0); valid for atomicMax since value >= 0
    uint32_t count;     // particles measured
};

// Simulation memory arena: hierarchy = data category -> chunk -> atom.
// While chunk data represents the spatial partitioning of the simulation, the physical addresses are not tied
// to specific regions of the simulation. As the user's view pans across the scene, out-of-view chunk data is
// unloaded and new in-view data is loaded into those same memory slots, causing decoherence between the
// data's position in the simulation and their physical addresses. The locations of these axis-bound
// discontinuity "seams" are tracked in a device-resident __constant__ "torus" variable, so named because each
// rolling seam traverses the chunk index space under a toroidal topology - each seam wraps back around to
// the start when it progresses through all the chunk boundaries (along its axis).
class PBFArena : public DeviceArena
{
  public:
    // Inner chunk data: data of atoms owned by my chunk. Capacity = kMaxAtoms.
    // These data define the bulk of the simulation state. Some of this data is shared between chunks during
    // each tick, but is only ever mutated by the parent chunk.
    uint32_t* offsets = nullptr; // Bit-packed [start, end) indices of each grid cell
    float2* pos[2]{};            // pos[0] = current, pos[1] = predicted
    float2* vel   = nullptr; // Equal to v * dt - i.e. displacement, not true velocity. dt is given by kPBF_dt
    float* lambda = nullptr;
    int32_t* chunk_pop = nullptr; // Per chunk

    // Migration data: migration buffers for atoms wishing to enter my chunk. Capacity = PBF_MIG_CAP,
    // drained once per substep.
    // If the migration buffers reach capacity, the original chunks retain their outgoing migrants
    // until queued migrants are drained. If inner atom capacity is reached before the migration buffer fully
    // drains, residual migrants remain queued until space is freed.
    float2* mig_pos    = nullptr; // Migration buffer for inbound atom positions
    float2* mig_vel    = nullptr; // Likewise for velocities
    int32_t* mig_count = nullptr; // Number of inbound atoms in migration queue

    // Halo data: neighbouring chunks' atom data that may interact with my outer atoms. Capacity =
    // PBF_HALO_ATOMS. The halo is organised into grid cells (max 8 atoms each) which are arranged by
    // neighbour position relative to my chunk: side regions (N, S, E, W) w/ 16 cells each and corner regions
    // (NW, NE, SW, SE) w/ one cell each. Halo data is directly appended to inner chunk data in shared memory
    // for indexing convenience.
    uint32_t* halo_offsets = nullptr; // Offsets begin at kMaxAtoms as halo data is appended to main data
    float2* halo_pos[2]{}; // Double buffered data still being read isn't overwritten during iterations
    float2* halo_vel   = nullptr;
    float* halo_lambda = nullptr;

    DensityStats* stats = nullptr;

    PBFArena() { build(); }
    ~PBFArena() { demolish(); }

  private:
    void fields();
};

struct PBFTickStaging
{
    PBFTickStaging() = default;
    ~PBFTickStaging()
    {
        if (staged) { cudaFreeHost(staged); }
    }

    void init(
        View initial_target,
        int2 initial_seams,
        cudaStream_t stream
    );

    View& target() { return staged->target; }
    int2& torus() { return staged->torus; }

    void outputTargetUpload(cudaStream_t stream);
    void torusUpload(cudaStream_t stream);

    PBFTickStaging(const PBFTickStaging&)            = delete;
    PBFTickStaging& operator=(const PBFTickStaging&) = delete;

  private:
    struct Staged
    {
        View target;
        int2 torus;
    };
    Staged* staged = nullptr; // one pinned allocation, both fields
};
// Instantiates the complete tick graph starting from substep 0 and ending when the final state is handed over
// to the renderer.
void instantiatePBFGraph(
    GraphEnv& g,
    PBFArena& pbf
);
// Launches a "hosepipe" style fluid emitter kernel to populate the simulation. Emission rate is determined by
// velocity and nozzle width.
int32_t hosePipe(
    const cudaStream_t stream, // PBF graph stream to prevent mid-tick migration channel contention
    const PBFArena& pbf,       // Chunk memory locations
    const float2 origin,       // Nozzle centre, absolute scene coords
    const float2 velocity,     // Base velocity before jitter is added
    const float nozzle_width,  // Number of atoms across the nozzle
    const float spacing,       // Grid spacing between atoms
    const float vel_jitter, // Sets the standard deviation of the velocity randomiser (philox, gaussian dist.)
    const uint64_t tick     // Used to seed the prng
);

// ===== MPM declarations ============================================

// Wrapper for MPM statistics
struct MPMStats
{
    double x, x2;   // Measured density sum(density/density_ref − 1) and sum(...)^2
    double xj, xj2; // J-implied density sum(1/J − 1), sum(...)^2
    double n;       // particles sampled
};

class MPMArena : public DeviceArena
{
  public:
    // Node grid: double buffered so resets can run concurrently with the substep; has a 2-node halo around
    // the simulation bounds to prevent OOB memory reads instead of adding an extra layer of indexing
    // arithmetic.
    float4* grid[2];

    // MP (material point) data: encodes the physical state of the material. Each unique index below kNumAtoms
    // corresponds to an individual simulated MP.
    float2* pos =
        nullptr; // Positions relative to simulation space, where the origin is in the top left corner
    float2* vel = nullptr; // Velocities (actual, not the substep displacements of the PBF implementation)
    float4* C   = nullptr; // Velocity gradient matrices: encodes the rotation/shear at each point
    float4* F   = nullptr; // Deformation gradient tensors, maintained but currently unused
    float* J    = nullptr; // Volumetric Jacobian values

    int32_t* num_points = nullptr; // 2 slots, both list the total number of points in the simulation. Slot 0
                                   // is authoritative and used for indexing, slot 1 is used to stage changes
                                   // to the population, after which its value overwrites that of slot 0.

    MPMStats* stats = nullptr;
    MPMArena() { build(); }
    ~MPMArena() { demolish(); }

  private:
    void fields();
};

// Vehicle to allow the graph instantiation function to return multiple nodes. Only contains nodes that need
// parameter updates at runtime.
struct MPMNodeHandles
{
    cudaGraphNode_t clear;
    cudaGraphNode_t output;
};

int32_t hosePipe(
    const cudaStream_t stream,
    MPMArena& mpm,
    const float2 origin,
    const float2 velocity,
    const float nozzle_width,
    const float spacing,
    const float vel_jitter,
    const uint64_t tick
);
void instantiateMPMGraph(
    GraphEnv& g_env,
    MPMArena& mpm,
    bool diagnostics,
    float ref_densit = 1
);
struct MPMTickStaging
{
    MPMTickStaging() = default;
    ~MPMTickStaging()
    {
        if (staged) { cudaFreeHost(staged); }
    }

    void init(
        View initial_target,
        int2 initial_seams,
        cudaStream_t stream
    );

    View& target() { return staged->target; }
    int2& torus() { return staged->torus; }

    void outputTargetUpload(cudaStream_t stream);
    void torusUpload(cudaStream_t stream);

    MPMTickStaging(const MPMTickStaging&)            = delete;
    MPMTickStaging& operator=(const MPMTickStaging&) = delete;

  private:
    struct Staged
    {
        View target;
        int2 torus;
    };
    Staged* staged = nullptr; // one pinned allocation, both fields
};

// ===== Implicit MPM ========================================================

struct EmitterParams
{ // host-owned, uploaded between ticks
    float2 origin;
    float2 dir; // unit vector: (cos θ, sin θ) normalise on the host
    float width;
    float speed;
    uint32_t id;
    uint8_t active;
};

struct EmitterState
{ // device-owned, persists across ticks
    float phase;
    uint32_t id;
    float2 prev_origin;
    float2 prev_dir;
};

class ImpMPMArena : public DeviceArena
{
  public:
    // Chunk data
    int32_t* chunk_pop   = nullptr; // Number of resident points in each chunk
    int32_t* migrant_pop = nullptr; // Number of migrants in each chunk waiting to join the resident pool;
    int8_t* chunk_status = nullptr; // -1 = OOB, 0 = inactive, 1 = partially active, 2 = fully active
    bool* fluid_status = nullptr; // Does a chunk's inner subgrid have any cells that hit the fluid threshold?
    // Coarse correction data
    float* dgnl = nullptr;
    float* rhs  = nullptr;
    float* sx   = nullptr;
    float* sy   = nullptr;
    float* e    = nullptr;
    // Grid data: momentum and mass contributions are associated with the sides/faces of the grid cells rather
    // than the cells themselves. "u_" and "v_" prefixes denote faces with x- and y-aligned normal vectors,
    // lack of prefix denotes grid cells themselves.
    uint8_t* cell_type = nullptr; // Lower bits: 0 = solid, 1 = fluid, 2 = air.
    float* u_vel       = nullptr;
    float* u_mass      = nullptr;
    float* v_vel       = nullptr;
    float* v_mass      = nullptr;
    float* b           = nullptr;
    float* p_hat[2]{}; // Ping-pong buffer for cell pressure values. Warm-started from the previous substep.
                       // Only gets reset when a chunk regains fluid after being empty, otherwise it remains
                       // stale indefinitely.
    // Particle data: encodes the physical state of the material. Particle positions are set in chunk-local
    // coordinates.
    float* pos_x = nullptr; // Position values in chunk-relative coordinates
    float* pos_y = nullptr;
    float* vel_x = nullptr; // Actual velocity, not the substep displacements of the PBF implementation
    float* vel_y = nullptr;
    float* C_11  = nullptr; // Velocity gradient matrices. Encodes the rotation/shear at each point
    float* C_12  = nullptr;
    float* C_21  = nullptr;
    float* C_22  = nullptr;
    // Emitter data: tracks which emitters are active, their settings and their phases
    EmitterParams* emit_params{};
    EmitterState* emit_state{};
    // Host data
    HostSpan<EmitterParams> h_emit_params{};

    ImpMPMArena() { build(); }
    ~ImpMPMArena() { demolish(); }

  private:
    void fields();
};

void instantiateImpMPMGraph(
    GraphEnv& g,
    ImpMPMArena& mpm,
    DiagnosticsArena& deb
);

// For initialisation only
int32_t populateImpMPM(
    ImpMPMArena& mpm,
    const float2 volume, // Global (X, Y) dims of the fluid rectangle in units of grid cell width
    const float2 centre, // Centre point of the fluid rectangle
    const cudaStream_t stream,
    const float jitter // Fraction of MAX_VEL
);

struct ImpMPMTickStaging
{
    ImpMPMTickStaging() = default;
    ~ImpMPMTickStaging()
    {
        if (staged) { cudaFreeHost(staged); }
    }

    void init(
        View initial_target,
        int2 initial_seams,
        cudaStream_t stream
    );

    View& target() { return staged->target; }
    int2& torus() { return staged->torus; }

    void outputTargetUpload(cudaStream_t stream);
    void torusUpload(cudaStream_t stream);

    ImpMPMTickStaging(const ImpMPMTickStaging&)            = delete;
    ImpMPMTickStaging& operator=(const ImpMPMTickStaging&) = delete;

  private:
    struct Staged
    {
        View target;
        int2 torus;
    };
    Staged* staged = nullptr; // one pinned allocation, both fields
};

} // namespace eng