// Standard libs
#include <cstring>
#include <stdint.h>
// My libs
#include "common/umbrella.h"
#include "cuda-engine/cuda-engine.h"
#include "render/cuda-interface.h"
#include "render/cuda-internal.cuh"

using namespace eng;

static struct
{
    cudaExternalMemory_t mem[CUDA_ENGINE_MAX_BUFFERS];
    uint8_t* pixels[CUDA_ENGINE_MAX_BUFFERS];
    uint32_t buffer_count;
    cudaExternalSemaphore_t sem_signal; // CUDA signals: "kernel N done"
    cudaExternalSemaphore_t sem_wait;   // CUDA waits:   "copy N done"
    cudaStream_t stream;
    uint32_t buf_row_pitch;
    uint32_t width;  // Current source: the GUISettings struct in the master thread
    uint32_t height; // Current source: the GUISettings struct in the master thread
    int32_t initialised;
    int32_t last_error; // Needs thread_local when multithreading
} g{};

// Video recording
static FILE* g_rec         = nullptr;
static uint8_t* g_rec_buf  = nullptr; // pinned
static int32_t g_last_slot = -1;

static int32_t record(cudaError_t e)
{
    g.last_error = (int32_t)e; // Careful when multithreading
    return (e == cudaSuccess) ? 0 : -1;
}

int32_t cuda_engine_init(
    const CudaStreamPriority& priority,
    const CudaEngineDeviceDesc* d
)
{
    if (!d || !d->cuda_fence_handle || !d->d3d_fence_handle) { return -4; }
    if (g.initialised) { return -5; }
    int32_t count = 0, chosen = -1;
    if (record(cudaGetDeviceCount(&count)) != 0) { return -1; }

    for (int32_t i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) { continue; }
        if (p.luidDeviceNodeMask == 0) { continue; }
        if (memcmp(p.luid, d->adapter_luid, sizeof(p.luid)) == 0) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) { return -2; }

    if (record(cudaSetDevice(chosen)) != 0) { return -1; }
    if (record(cudaFree(0)) != 0) { return -1; } // force context creation

    cudaExternalSemaphoreHandleDesc sd{};
    sd.type  = cudaExternalSemaphoreHandleTypeD3D12Fence;
    sd.flags = 0;

    sd.handle.win32.handle = d->cuda_fence_handle;
    if (record(cudaImportExternalSemaphore(&g.sem_signal, &sd)) != 0) { return -1; }

    sd.handle.win32.handle = d->d3d_fence_handle;
    if (record(cudaImportExternalSemaphore(&g.sem_wait, &sd)) != 0) {
        cudaDestroyExternalSemaphore(g.sem_signal);
        g.sem_signal = nullptr;
        return -1;
    }

    if (record(cudaStreamCreateWithPriority(&g.stream, cudaStreamNonBlocking, priority)) != 0) {
        cudaDestroyExternalSemaphore(g.sem_signal);
        cudaDestroyExternalSemaphore(g.sem_wait);
        g.sem_signal = nullptr;
        g.sem_wait   = nullptr;
        return -1;
    }

    g.initialised = 1;
    return 0;
}

int32_t cuda_engine_bind_buffers(const CudaEngineBufferDesc* b)
{
    if (!g.initialised) { return -3; }
    if (!b || b->buffer_count == 0 || b->buffer_count > CUDA_ENGINE_MAX_BUFFERS) { return -4; }
    if (g.buffer_count != 0) {
        return -5; // unbind first
    }

    int32_t rc = -1;
    for (uint32_t i = 0; i < b->buffer_count; ++i) {
        if (!b->resource_handles[i]) {
            rc = -4;
            goto fail;
        }

        cudaExternalMemoryHandleDesc md{};
        md.type                = cudaExternalMemoryHandleTypeD3D12Resource;
        md.handle.win32.handle = b->resource_handles[i];
        md.size                = b->allocation_bytes;
        md.flags               = cudaExternalMemoryDedicated;
        if (record(cudaImportExternalMemory(&g.mem[i], &md)) != 0) { goto fail; }

        cudaExternalMemoryBufferDesc bd{};
        bd.offset = 0;
        bd.size   = b->buf_bytes;
        bd.flags  = 0;
        if (record(cudaExternalMemoryGetMappedBuffer((void**)&g.pixels[i], g.mem[i], &bd)) != 0) {
            goto fail;
        }
    }

    g.buffer_count  = b->buffer_count;
    g.buf_row_pitch = b->buf_row_pitch;
    g.width         = b->width;
    g.height        = b->height;
    return 0;

fail:
    for (uint32_t i = 0; i < CUDA_ENGINE_MAX_BUFFERS; ++i) {
        if (g.pixels[i]) {
            cudaFree(g.pixels[i]);
            g.pixels[i] = nullptr;
        }
        if (g.mem[i]) {
            cudaDestroyExternalMemory(g.mem[i]);
            g.mem[i] = nullptr;
        }
    }
    return rc;
}

void cuda_engine_unbind_buffers(void)
{
    if (g.buffer_count == 0) { return; }

    cudaStreamSynchronize(g.stream); // queued kernels may still write these

    for (uint32_t i = 0; i < CUDA_ENGINE_MAX_BUFFERS; ++i) {
        if (g.pixels[i]) {
            cudaFree(g.pixels[i]);
            g.pixels[i] = nullptr;
        }
        if (g.mem[i]) {
            cudaDestroyExternalMemory(g.mem[i]);
            g.mem[i] = nullptr;
        }
    }
    g.buffer_count  = 0;
    g.buf_row_pitch = g.width = g.height = 0;
}

void cuda_engine_shutdown(void)
{
    if (!g.initialised) { return; }
    cuda_engine_unbind_buffers();
    if (g.sem_signal) { cudaDestroyExternalSemaphore(g.sem_signal); }
    if (g.sem_wait) { cudaDestroyExternalSemaphore(g.sem_wait); }
    if (g.stream) { cudaStreamDestroy(g.stream); }
    g = {};

    if constexpr (RECORDING) {
        if (g_rec) { // flushes and finalises the file
            _pclose(g_rec);
            g_rec = nullptr;
        }
        if (g_rec_buf) {
            cudaFreeHost(g_rec_buf);
            g_rec_buf = nullptr;
        }
    }
}

int32_t cuda_engine_last_error(void) { return g.last_error; }
const char* cuda_engine_error_name(int32_t err) { return cudaGetErrorName((cudaError_t)err); }

#pragma warning(push)
#pragma warning(disable : 4100)
#pragma warning(disable : 4127)
int32_t cuda_engine_render_frame(
    GUISettings settings,
    const View tick_data,
    uint64_t wait_value,
    uint64_t signal_value,
    uint64_t frame,
    uint32_t buffer_index
)
{
    if (g.buffer_count == 0) { return -3; }

    cudaExternalSemaphoreWaitParams wp{};
    wp.params.fence.value = wait_value;
    CUDACHECK(cudaWaitExternalSemaphoresAsync(&g.sem_wait, &wp, 1, g.stream));

    launchFill(settings, tick_data, g.pixels[buffer_index], g.buf_row_pitch, g.width, g.height, g.stream);

    CUDACHECK(cudaStreamSynchronize(g.stream));
    if (RECORDING && tick_data.slot != g_last_slot) {
        g_last_slot      = tick_data.slot;
        const size_t row = (size_t)g.width * 4;
        if (!g_rec) {
            CUDACHECK(cudaMallocHost((void**)&g_rec_buf, row * g.height));
            char cmd[512];
            snprintf(
                cmd,
                sizeof(cmd),
                "ffmpeg -y -f rawvideo -pix_fmt rgba -s %ux%u -framerate 125/4 -i - "
                "-c:v libx264rgb -qp 0 -preset ultrafast master.mkv",
                g.width,
                g.height
            );
            g_rec = _popen(cmd, "wb");
        }
        CUDACHECK(cudaMemcpy2D(
            g_rec_buf,
            row,
            g.pixels[buffer_index],
            g.buf_row_pitch,
            row,
            g.height,
            cudaMemcpyDeviceToHost
        ));
        fwrite(g_rec_buf, 1, row * g.height, g_rec);
    }
    CUDACHECK(cudaGetLastError());

    cudaExternalSemaphoreSignalParams sp{};
    sp.params.fence.value = signal_value;
    CUDACHECK(cudaSignalExternalSemaphoresAsync(&g.sem_signal, &sp, 1, g.stream));
    return 0;
}
#pragma warning(pop)

__host__ void launchFill(
    const GUISettings settings,
    const View tick_data,
    uint8_t* buf_base,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const cudaStream_t stream
)
{
    dim3 block(32, 16);
    const int32_t x_axis_warps = (rect_w + block.x - 1) / block.x;
    const int32_t y_axis_warps = (rect_h + block.y - 1) / block.y;
    dim3 grid(x_axis_warps, y_axis_warps);
    backgroundKernel<<<grid, block, 0, stream>>>(
        buf_base,
        buf_row_pitch,
        rect_w,
        rect_h,
        tick_data.chunk_dim,
        settings.render_scale
    );

    block = dim3(256);
    grid  = dim3(tick_data.x_chunks, tick_data.y_chunks);
    drawKernel<<<grid, block, 0, stream>>>(
        buf_base,
        tick_data,
        buf_row_pitch,
        rect_w,
        rect_h,
        settings.render_scale,
        settings.mode
    );
}
__global__ void backgroundKernel(
    uint8_t* buf_base,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const float chunk_dim,
    const float render_scale
)
{
    auto pixel = [&](int32_t X, int32_t Y)
    { return reinterpret_cast<uchar4*>(buf_base + (size_t)Y * buf_row_pitch) + X; };

    const int32_t rect_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t rect_y = blockIdx.y * blockDim.y + threadIdx.y;
    if ((size_t)rect_x >= rect_w || (size_t)rect_y >= rect_h) { return; }
    const bool chunk_x_boundary = (rect_x % (int32_t)floorf(chunk_dim * render_scale)) == 0;
    const bool chunk_y_boundary = (rect_y % (int32_t)floorf(chunk_dim * render_scale)) == 0;
    if (chunk_x_boundary || chunk_y_boundary) {
        uchar4* pxl = pixel(rect_x, rect_y);
        pxl->x      = 0;
        pxl->y      = 0;
        pxl->z      = 0;
        pxl->w      = 255;
    } else {
        uchar4* pxl = pixel(rect_x, rect_y);
        pxl->x      = 255u - (uint8_t)(100.f * ((float)rect_y / (float)rect_h));
        pxl->y      = 160u - (uint8_t)(100.f * ((float)rect_y / (float)rect_h));
        pxl->z      = 80;
        pxl->w      = 255;
    }
}
__global__ void drawKernel(
    uint8_t* buf_base,
    const View tick_data,
    const size_t buf_row_pitch,
    const uint32_t rect_w,
    const uint32_t rect_h,
    const float render_scale,
    const RenderMode mode
)
{
    auto pixel = [&](int32_t X, int32_t Y)
    { return reinterpret_cast<uchar4*>(buf_base + (size_t)Y * buf_row_pitch) + X; };

    constexpr int32_t BLOCKSIZE = 256;
    const int32_t chunk_cap     = tick_data.chunk_cap;
    const int32_t x_chunks      = tick_data.x_chunks;
    const int32_t ppt           = (chunk_cap + BLOCKSIZE - 1) / BLOCKSIZE; // Particless per thread

    const int2 chunk        = {(int32_t)blockIdx.x, (int32_t)blockIdx.y};
    const int32_t chunk_num = chunk.x + chunk.y * x_chunks;
    const int32_t n         = min(tick_data.chunk_pop[chunk_num], (int32_t)chunk_cap);

    for (int32_t p = 0; p < ppt; ++p) {
        const int32_t atom = threadIdx.x + p * BLOCKSIZE;
        if (atom >= n) { break; }
        const float2 p_pos   = tick_data.pos[chunk_num * chunk_cap + atom];
        const int32_t rect_x = (int32_t)(p_pos.x * render_scale);
        const int32_t rect_y = (int32_t)(p_pos.y * render_scale);
        if ((size_t)rect_x >= rect_w || (size_t)rect_y >= rect_h) { continue; }

        uint8_t R = 140u;
        uint8_t G = 210u;
        uint8_t B = 255u;
        uint8_t A = 255;

        if (mode == RenderMode::VEL_COLOURS) {
            const float2 p_vel    = tick_data.vel[chunk_num * chunk_cap + atom];
            const uint8_t min_RGB = 150u;
            const float mult      = 25.f;
            R = min_RGB + (uint8_t)fminf(mult * abs(p_vel.x) * 255.f, 255.f - (float)min_RGB);
            G = 0u;
            B = min_RGB + (uint8_t)fminf(mult * abs(p_vel.y) * 255.f, 255.f - (float)min_RGB);
        }

        uchar4 new_pxl = {R, G, B, A};

        constexpr int32_t lo = -2;
        constexpr int32_t hi = 2;
        for (int32_t i = lo; i <= hi; ++i) {
            if (rect_y + i >= rect_h || rect_y + i < 0) { continue; }
            for (int32_t j = lo; j <= hi; ++j) {
                if (rect_x + j >= rect_w || rect_x + j < 0) { continue; }
                if (abs(i) == hi && abs(j) == hi) { continue; }
                uchar4* pxl = pixel(rect_x + j, rect_y + i);
                *pxl        = alpha(new_pxl, *pxl);
            }
        }
    }
}

__device__ __forceinline__ uchar4 alpha(
    uchar4 over_layer,
    uchar4 under_layer
)
{
    constexpr float c = 1.f / 255.f;
    const float a     = (float)over_layer.w * c;
    const float ia    = 1.f - a;

    const uint8_t R = (uint8_t)((float)over_layer.x * a + (float)under_layer.x * ia + 0.5f);
    const uint8_t G = (uint8_t)((float)over_layer.y * a + (float)under_layer.y * ia + 0.5f);
    const uint8_t B = (uint8_t)((float)over_layer.z * a + (float)under_layer.z * ia + 0.5f);

    return {R, G, B, 255u};
}