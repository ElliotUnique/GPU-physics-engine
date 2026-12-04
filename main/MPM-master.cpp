// clang-format off

// Standard libs
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <thread>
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

constexpr auto RECORD_PERIOD      = std::chrono::milliseconds(150);
constexpr int32_t SAMPLE_INTERVAL = 90;
constexpr bool DIAGNOSTICS        = false;
// Hosepipe settings
constexpr float2 origin        = {30.f, 30.f};
constexpr float2 velocity      = {18.f, 0.f};
constexpr float spacing        = 1.05f * 1.2f;
constexpr float jitter         = spacing * 0.2f;
constexpr int32_t TARGET_COUNT = 100000;
constexpr float nozzle_width   = 32.f;

constexpr float r_scale       = 3.f;
constexpr float window_width  = (float)MPM_X_CHUNKS * MPM_CHUNK_DIM * r_scale;
constexpr float window_height = (float)MPM_Y_CHUNKS * MPM_CHUNK_DIM * r_scale;

void recordSample(
    float& cum_tot,
    float& longest,
    const MPMArena& mpm,
    double& dens_mean,
    double& dens_sd,
    double& imp_dens_mean,
    GraphEnv& g
);

int32_t main()
{
    timeBeginPeriod(1);

    MPMArena mpm;
    OutputBuffer buff(MPM_X_CHUNKS, MPM_Y_CHUNKS, MPM_CHUNK_DIM, MPM_CHUNK_CAP);

    CUDACHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 32u << 20));
    CudaStreamPriority least = 0, greatest = 0;
    CUDACHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    GraphEnv g{};
    g.priority = least;
    instantiateMPMGraph(g, mpm, DIAGNOSTICS, MASS / (spacing * spacing));

    const View initial_output_target = buff.writeTarget();
    const int2 initial_torus_seams   = {0, 0};
    MPMTickStaging stg;
    stg.init(initial_output_target, initial_torus_seams, g.stream);

    Bell bell{};
    ThreadSlot slots[WORKER_THREADS];
    uint64_t seen = 0;

    GUISettings settings{};
    settings.rect_width   = (uint32_t)floorf(window_width);
    settings.rect_height  = (uint32_t)floorf(window_height);
    settings.FPS          = (1000 + MSPT - 1) / MSPT;
    settings.render_scale = r_scale;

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

    auto next_tick             = std::chrono::steady_clock::now();
    uint64_t tick              = 0;
    uint64_t tick_last_sampled = 0;
    CUDACHECK(cudaGraphLaunch(g.exec, g.stream));
    CUDACHECK(cudaEventRecord(g.tick_done, g.stream));
    next_tick += TICK_DURATION;
    ++tick;

    float cum_tot        = 0.f;
    float longest        = 0.f;
    int32_t atoms        = 0;
    double dens_mean     = 0.;
    double dens_sd       = 0.;
    double imp_dens_mean = 0.;
    for (;;) {
        std::unique_lock lk(bell.m);
        bell.cv.wait_until(lk, next_tick, [&] { return bell.board != seen; });
        seen = bell.board;
        lk.unlock();

        if (slots[0].load() == Status::EXIT) { break; }

        if (std::chrono::steady_clock::now() >= next_tick) {
            const cudaError_t eq = cudaEventQuery(g.tick_done);
            if (eq == cudaErrorNotReady) { continue; }
            CUDACHECK(eq);
            buff.roll();
            const View tgt = buff.writeTarget();
            stg.target()   = tgt;
            stg.outputTargetUpload(g.stream);
            if (tick - tick_last_sampled == SAMPLE_INTERVAL) {
                printf("\n\n------- Tick %u -------", (uint32_t)tick);
                printf("\nAverage tick duration = %f ms", cum_tot / (double)SAMPLE_INTERVAL);
                printf("\nLongest tick = %f ms", longest);
                printf("\nSimulating %i atoms", atoms);
                if constexpr (DIAGNOSTICS) {
                    printf("\nMean particle density = %f", dens_mean / (double)SAMPLE_INTERVAL);
                    printf("\nParticle density std dev = %f", dens_sd / (double)SAMPLE_INTERVAL);
                    printf("\nMean J-implied particle density = %f", imp_dens_mean / (double)SAMPLE_INTERVAL);
                }
                cum_tot           = 0.f;
                longest           = 0.f;
                dens_mean         = 0.;
                dens_sd           = 0.;
                imp_dens_mean     = 0.;
                tick_last_sampled = tick;
            }
            if (atoms < TARGET_COUNT) {
                atoms += hosePipe(g.stream, mpm, origin, velocity, nozzle_width, spacing, jitter, tick);
            }
            if (tick >= 2) { recordSample(cum_tot, longest, mpm, dens_mean, dens_sd, imp_dens_mean, g); }

            CUDACHECK(cudaGraphLaunch(g.exec, g.stream));
            CUDACHECK(cudaEventRecord(g.tick_done, g.stream));
            const cudaError_t sq = cudaStreamQuery(g.stream); // Force WDDM flush
            if (sq != cudaErrorNotReady) { CUDACHECK(sq); }

            next_tick += RECORDING ? RECORD_PERIOD : TICK_DURATION;
            ++tick;
        }
    }
    slots[0].store(Status::EXIT);
    CUDACHECK(cudaStreamSynchronize(g.stream));
    timeEndPeriod(1);
    return 0;
}

void recordSample(
    float& cum_tot,
    float& longest,
    const MPMArena& mpm,
    double& dens_mean,
    double& dens_sd,
    double& imp_dens_mean,
    GraphEnv& g
)
{
    float ms = 0.f;
    CUDACHECK(cudaEventElapsedTime(&ms, g.t0, g.t1));
    MPMStats stats{};
    if constexpr (DIAGNOSTICS) {
        CUDACHECK(cudaMemcpy(&stats, mpm.stats, sizeof(MPMStats), cudaMemcpyDeviceToHost));
        double x       = stats.x / stats.n;
        double x2      = stats.x2 / stats.n;
        double xj      = stats.xj / stats.n;
        dens_mean     += 1 + x;
        dens_sd       += sqrt(x2 - (x * x));
        imp_dens_mean += 1 + xj;
    }

    longest  = std::max(ms, longest);
    cum_tot += ms;
}