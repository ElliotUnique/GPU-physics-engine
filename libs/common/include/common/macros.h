#ifndef ENGINE_DEBUG
#define ENGINE_DEBUG 0
#endif

#pragma once

#define COMPUTE_SANITIZER 0
#define RENDERING_MODE 1 // 0 prevents the entire rendering/GUI pipeline from being compiled

extern "C" __declspec(dllimport) void __stdcall OutputDebugStringA(const char*);

#define CUDACHECK(x)                                                                                         \
    do {                                                                                                     \
        cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) {                                                                             \
            char buf_[512];                                                                                  \
            snprintf(                                                                                        \
                buf_,                                                                                        \
                sizeof buf_,                                                                                 \
                "%s:%d %s -> %s (%s)\n",                                                                     \
                __FILE__,                                                                                    \
                __LINE__,                                                                                    \
                #x,                                                                                          \
                cudaGetErrorName(e_),                                                                        \
                cudaGetErrorString(e_)                                                                       \
            );                                                                                               \
            OutputDebugStringA(buf_);                                                                        \
            __debugbreak();                                                                                  \
        }                                                                                                    \
    } while (0)