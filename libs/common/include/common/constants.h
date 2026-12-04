#pragma once
// Standard libs
#include <chrono>
#include <stdint.h>
// My libs
#include <common/umbrella.h>

// ===== General =================================
constexpr float FLOAT_ERROR = 1e-9f;

// ===== Parallelism =============================
constexpr size_t NUM_SMs          = 9;
constexpr size_t SM_BYTES         = 1024u * 96u;
constexpr size_t SATURATION       = 2048u;
constexpr uint32_t WORKER_THREADS = 1;

// ===== Core Physics ============================
constexpr int32_t MSPT       = 32;
constexpr auto TICK_DURATION = std::chrono::milliseconds(MSPT);
constexpr float TICK_DT      = std::chrono::duration<float>(TICK_DURATION).count();
constexpr float MASS         = 1.f;
constexpr float INV_MASS     = 1.f / MASS;
constexpr float PI           = 3.14159f;