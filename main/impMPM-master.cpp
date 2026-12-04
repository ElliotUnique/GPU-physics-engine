// clang-format off
// Standard libs
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdint.h>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <iostream>
// Windows libs
#include <windows.h>
#include <timeapi.h>
// CUDA libs
#include <cuda_runtime_api.h>
#include <vector_types.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/cuda-engine.h"
#include "render/renderer.h"
// clang-format on

using namespace eng;

// ===== Program Settings ==================================================================
// Recordings
constexpr auto RECORD_PERIOD = std::chrono::milliseconds(150);
// Emitter params
constexpr bool HOSE                = true;
constexpr int32_t target_particles = 200 * 1000;
constexpr float2 emitter_origin    = {34.f, 2.f * 68.f};
constexpr float emitter_angle      = PI * 0.25f;
constexpr float emitter_width      = 20.f;
constexpr float emitter_speed      = 800;
constexpr uint32_t emitter_ID      = 1;
constexpr uint8_t emitter_active   = true;
// Fluid init
constexpr bool INIT_FLUID = false;
constexpr float vol_x     = (float)(IMP_X_CHUNKS - 2) * INNER_GRID_WIDTH;
constexpr float vol_y     = (float)(IMP_Y_CHUNKS - 2) * INNER_GRID_WIDTH;
constexpr float cx        = (float)IMP_X_CHUNKS * INNER_GRID_WIDTH * 0.5f;
constexpr float cy        = (float)IMP_Y_CHUNKS * INNER_GRID_WIDTH - vol_y * 0.5f;
constexpr float jitter    = 0.f;
// GUI
constexpr float scale_to_X       = 1920.f / (IMP_CHUNK_DIM * (float)IMP_X_CHUNKS);
constexpr float scale_to_Y       = 1000.f / (IMP_CHUNK_DIM * (float)IMP_Y_CHUNKS);
constexpr float r_scale          = 1.5f; //(scale_to_X < scale_to_Y) ? scale_to_X : scale_to_Y;
constexpr float window_width     = (float)IMP_X_CHUNKS * IMP_CHUNK_DIM * r_scale;
constexpr float window_height    = (float)IMP_Y_CHUNKS * IMP_CHUNK_DIM * r_scale;
constexpr RenderMode render_mode = RenderMode::RAW_PARTICLES;
// Diagnostics
constexpr DiagMode diag_mode = ENGINE_DEBUG ? DiagMode::TIER_1 : DiagMode::NONE;
const char* diag_data_path   = "C:/dev/physics-engine/diagnostics";
const char* run_name         = "rho_j_run";
// Tick limits
constexpr uint64_t RUN_TICKS       = 32;
constexpr uint64_t SAMPLE_INTERVAL = 90u;
constexpr uint64_t SANITIZER_TICKS = 6u;

void recordSample(
    int32_t& sample_count,
    float& duration_sum,
    float& lag_sum,
    float& longest,
    const std::chrono::steady_clock::time_point next_tick,
    const GraphEnv& tick_g
);

// ===== Master Thread ==============================================================

int32_t main()
{
    namespace fs = std::filesystem;
    timeBeginPeriod(1);
    // Create new diagnostics directory
    fs::path diag_dir{};
    if constexpr (diag_mode != DiagMode::NONE) {
        diag_dir = fs::path(diag_data_path) / run_name;
        std::error_code ec;
        fs::create_directories(diag_dir, ec);
        if (ec) { std::cerr << "Path creation failed" << std::endl; }
    }

    // Initialise data buffers
    ImpMPMArena imp;
    DiagnosticsArena diag(diag_mode);
    diag.initDiagFiles(diag_dir);
    OutputBuffer buff(IMP_X_CHUNKS, IMP_Y_CHUNKS, IMP_CHUNK_DIM, RESIDENT_CAP);

    // Instantiate graph
    CUDACHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 32u << 20));
    CudaStreamPriority least = 0, greatest = 0;
    CUDACHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    GraphEnv tick_g{};
    tick_g.priority = least;
    instantiateImpMPMGraph(tick_g, imp, diag);

    // Write initial torus and tick output metadata onto the device
    const View initial_output_target = buff.writeTarget();
    const int2 initial_torus_seams   = {0, 0};
    ImpMPMTickStaging stg;
    stg.init(initial_output_target, initial_torus_seams, tick_g.stream);

    Bell bell{};
    ThreadSlot slots[WORKER_THREADS];
    uint64_t seen = 0;

#if RENDERING_MODE && !COMPUTE_SANITIZER
    GUISettings settings{};
    settings.rect_width   = (uint32_t)floorf(window_width);
    settings.rect_height  = (uint32_t)floorf(window_height);
    settings.FPS          = (1000 + MSPT - 1) / MSPT;
    settings.render_scale = r_scale;
    settings.mode         = render_mode;
    std::jthread gui(
        rend::winEngineGUI,
        std::ref(settings),
        std::ref(buff),
        std::ref(slots[0].status),
        std::ref(bell),
        std::ref(greatest)
    );
    slots[0].status.wait(Status::NEUTRAL, std::memory_order_acquire);
    slots[0].store(Status::NEUTRAL);
#endif

    auto next_tick     = std::chrono::steady_clock::now();
    uint64_t tick      = 0;
    float duration_sum = 0.f;
    float lag_sum      = 0.f;
    float longest      = 0.f;

    int32_t sample_count      = 0;
    uint64_t last_sample_tick = tick;
    auto last_sample_wall     = next_tick;

    // Initial empty tick to initialise systems
    CUDACHECK(cudaGraphLaunch(tick_g.exec, tick_g.stream));
    CUDACHECK(cudaEventRecord(tick_g.tick_done, tick_g.stream));

    // Scene init
    CUDACHECK(cudaStreamSynchronize(tick_g.stream));
    if (INIT_FLUID) { populateImpMPM(imp, {vol_x, vol_y}, {cx, cy}, tick_g.stream, jitter); }
    bool full     = target_particles == 0;
    bool emitting = !full;
    EmitterParams emitter{};
    emitter.active                = (uint8_t)HOSE;
    emitter.origin                = emitter_origin;
    emitter.dir                   = {cos(emitter_angle), -sin(emitter_angle)};
    emitter.width                 = emitter_width;
    emitter.speed                 = emitter_speed;
    emitter.id                    = emitter_ID;
    imp.h_emit_params[0]          = emitter;
    imp.h_emit_params[1]          = emitter;
    imp.h_emit_params[1].origin.x = (float)IMP_X_CHUNKS * 68.f - emitter_origin.x;
    imp.h_emit_params[1].dir      = {-cos(emitter_angle), -sin(emitter_angle)};

    constexpr int64_t tick_limit = COMPUTE_SANITIZER ? SANITIZER_TICKS :
                                   ENGINE_DEBUG      ? RUN_TICKS :
                                                       UINT64_MAX;
    static_assert(
        !((diag_mode == DiagMode::TIER_3) && (tick_limit > 10)),
        "Tier 3 data creates large volumes of data: runs should be short"
    );
    for (; tick < tick_limit;) {
        std::unique_lock lk(bell.m);
        bell.cv.wait_until(lk, next_tick, [&] { return bell.board != seen; });
        seen = bell.board;
        lk.unlock();

        if (slots[0].load() == Status::EXIT) { break; }

        const auto wall_time = std::chrono::steady_clock::now();
        if (wall_time >= next_tick) {
            const cudaError_t eq = cudaEventQuery(tick_g.tick_done);
            if (eq == cudaErrorNotReady) { continue; }
            CUDACHECK(eq);
            // Print console data
            if (tick - last_sample_tick == SAMPLE_INTERVAL) {
                const float pace_ratio =
                    (float)SAMPLE_INTERVAL * TICK_DURATION / (wall_time - last_sample_wall);
                int32_t particles = 0;
                for (int32_t c = 0; c < IMP_NUM_CHUNKS; ++c) { particles += diag.h_chunk_pop[c]; }
                printf("\n\n------- Tick %u -------", (uint32_t)tick);
                printf("\nAverage tick duration: %f ms", duration_sum / (float)sample_count);
                printf("\nLongest tick: %f ms", longest);
                printf("\nLag: %f ms", lag_sum / (float)sample_count);
                printf("\nPace ratio: %f", pace_ratio);
                printf("\nSimulating %i particles", particles);
                duration_sum     = 0.f;
                longest          = 0.f;
                lag_sum          = 0.f;
                last_sample_tick = tick;
                last_sample_wall = wall_time;
                sample_count     = 0;
            }
            diag.saveData(tick, stg.torus());

            // Advance the output buffer before running the next tick
            buff.roll();
            stg.target() = buff.writeTarget();
            stg.outputTargetUpload(tick_g.stream);

            // Emitter lifetime control
            if (!full) {
                int32_t particles = 0;
                for (int32_t c = 0; c < IMP_NUM_CHUNKS; ++c) { particles += diag.h_chunk_pop[c]; }
                full = particles >= target_particles;
            } else if (full && emitting) {
                imp.h_emit_params[0].active = 0u;
                imp.h_emit_params[1].active = 0u;
                emitting                    = false;
            }

            if (tick >= 1) { recordSample(sample_count, duration_sum, lag_sum, longest, next_tick, tick_g); }
            CUDACHECK(cudaGraphLaunch(tick_g.exec, tick_g.stream));
            CUDACHECK(cudaEventRecord(tick_g.tick_done, tick_g.stream));

            const cudaError_t sq = cudaStreamQuery(tick_g.stream); // Force WDDM flush
            if (sq != cudaErrorNotReady) { CUDACHECK(sq); }

            next_tick += RECORDING ? RECORD_PERIOD : TICK_DURATION;
            ++tick;
        }
    }
    slots[0].store(Status::EXIT);
    CUDACHECK(cudaStreamSynchronize(tick_g.stream));
    diag.saveData(tick, stg.torus());
    timeEndPeriod(1);
    return 0;
}

void recordSample(
    int32_t& sample_count,
    float& duration_sum,
    float& lag_sum,
    float& longest,
    const std::chrono::steady_clock::time_point next_tick,
    const GraphEnv& tick_g
)
{
    sample_count++;
    float ms = 0.f;
    CUDACHECK(cudaEventElapsedTime(&ms, tick_g.t0, tick_g.t1));
    longest                 = std::max(ms, longest);
    duration_sum           += ms;
    const auto launch_time  = std::chrono::steady_clock::now();
    lag_sum                += std::chrono::duration<float, std::milli>(launch_time - next_tick).count();
}
