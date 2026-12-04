#pragma once
#include "common/umbrella.h"

__host__ void launchFill(
    const GUISettings settings,
    const View tick_output,
    uint8_t* buf_base,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const cudaStream_t stream
);
__global__ void backgroundKernel(
    uint8_t* buf_base,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const float chunk_dim,
    const float render_scale
);
__global__ void drawKernel(
    uint8_t* buf_base,
    const View tick_data,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const float render_scale,
    const RenderMode mode
);

__device__ __forceinline__ uchar4 alpha(
    uchar4 over_layer,
    uchar4 under_layer
);