// Standard libs
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <math.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <thread>
// CUDA libs
#include <cuda_runtime_api.h>
#include <vector_types.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/cuda-engine.h"
#include "render/renderer.h"

// Recordings
constexpr auto RECORD_PERIOD = std::chrono::milliseconds(150);
// Data settings
constexpr uint64_t SAMPLE_INTERVAL = 90u;
// Presentation settings
constexpr float scale_to_X    = 1920.f / (PBF_CHUNK_DIM * (float)PBF_X_CHUNKS);
constexpr float scale_to_Y    = 1000.f / (PBF_CHUNK_DIM * (float)PBF_Y_CHUNKS);
constexpr float r_scale       = 3.f; //(scale_to_X < scale_to_Y) ? scale_to_X : scale_to_Y;
constexpr float window_width  = (float)PBF_X_CHUNKS * PBF_CHUNK_DIM * r_scale;
constexpr float window_height = (float)PBF_Y_CHUNKS * PBF_CHUNK_DIM * r_scale;
// Hosepipe settings
constexpr float2 origin        = {(float)PBF_X_CHUNKS * float(PBF_Y_CHUNKS) / 3.f, PBF_CHUNK_DIM * 2.f};
constexpr float2 velocity      = {1.f, 0.f};
constexpr float nozzle_width   = 16.f;
constexpr float spacing        = 1.11f;
constexpr float pos_jitter     = spacing * 0.f;
constexpr int32_t TARGET_COUNT = 80000;

void recordSample(
    int32_t& sample_count,
    float& duration_sum,
    float& lag_sum,
    float& longest,
    const std::chrono::steady_clock::time_point next_tick,
    const GraphEnv& tick_g
);

int32_t main()
{
    GUISettings settings{};
    settings.rect_width   = (uint32_t)floorf(window_width);
    settings.rect_height  = (uint32_t)floorf(window_height);
    settings.FPS          = 60;
    settings.vsync        = false;
    settings.render_scale = r_scale;

    PBFArena pbf;
    OutputBuffer buff{PBF_X_CHUNKS, PBF_Y_CHUNKS, PBF_CHUNK_DIM, PBF_CHUNK_CAP};

    CUDACHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 32u << 20));
    CudaStreamPriority least = 0, greatest = 0;
    CUDACHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    GraphEnv tick_g{};
    tick_g.priority = least;
    instantiatePBFGraph(tick_g, pbf);

    const View initial_output_target = buff.writeTarget();
    const int2 initial_torus_seams   = {0, 0};
    PBFTickStaging stg;
    stg.init(initial_output_target, initial_torus_seams, tick_g.stream);

    Bell bell{};

    ThreadSlot slots[WORKER_THREADS];

    std::jthread gui(
        rend::winEngineGUI,
        std::ref(settings),
        std::ref(buff),
        std::ref(slots[0].status),
        std::ref(bell),
        std::ref(greatest)
    );
    uint64_t seen = 0;

    slots[0].status.wait(Status::NEUTRAL, std::memory_order_acquire);
    slots[0].store(Status::NEUTRAL);

    auto next_tick     = std::chrono::steady_clock::now();
    uint64_t tick      = 0;
    float duration_sum = 0.f;
    float lag_sum      = 0.f;
    float longest      = 0.f;
    int32_t atoms      = 0;

    int32_t sample_count      = 0;
    uint64_t last_sample_tick = tick;
    auto last_sample_wall     = next_tick;

    // Initial empty tick to initialise systems
    CUDACHECK(cudaGraphLaunch(tick_g.exec, tick_g.stream));
    CUDACHECK(cudaEventRecord(tick_g.tick_done, tick_g.stream));

    for (;;) {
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
                printf("\n\n------- Tick %u -------", (uint32_t)tick);
                printf("\nAverage tick duration: %f ms", duration_sum / (float)sample_count);
                printf("\nLongest tick: %f ms", longest);
                printf("\nLag: %f ms", lag_sum / (float)sample_count);
                printf("\nPace ratio: %f", pace_ratio);
                printf("\nSimulating %i particles", atoms);
                duration_sum     = 0.f;
                longest          = 0.f;
                lag_sum          = 0.f;
                last_sample_tick = tick;
                last_sample_wall = wall_time;
                sample_count     = 0;
            }
            cudaMemsetAsync(
                pbf.halo_offsets,
                0,
                (size_t)PBF_NUM_CHUNKS * PBF_HALO_CELLS * sizeof(uint32_t),
                tick_g.stream
            );
            // Advance the output buffer before running the next tick
            buff.roll();
            stg.target() = buff.writeTarget();
            stg.outputTargetUpload(tick_g.stream);

            if (tick >= 1) { recordSample(sample_count, duration_sum, lag_sum, longest, next_tick, tick_g); }

            if (atoms < TARGET_COUNT) {
                atoms +=
                    hosePipe(tick_g.stream, pbf, origin, velocity, nozzle_width, spacing, pos_jitter, tick);
            }

            CUDACHECK(cudaGraphLaunch(tick_g.exec, tick_g.stream));
            CUDACHECK(cudaEventRecord(tick_g.tick_done, tick_g.stream));

            const cudaError_t sq = cudaStreamQuery(tick_g.stream); // Force WDDM flush
            if (sq != cudaErrorNotReady) { CUDACHECK(sq); }

            next_tick += RECORDING ? RECORD_PERIOD : TICK_DURATION;
            ++tick;
        }
    }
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