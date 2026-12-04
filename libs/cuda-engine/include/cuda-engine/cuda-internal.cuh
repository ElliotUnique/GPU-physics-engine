#pragma once
// Standard libs
#include <cstdint>
// CUDA libs
#include <device_launch_parameters.h>
#include <vector_types.h>
// My libs
#include "common/umbrella.h"

#if defined(__CUDA_ARCH__)
#define DEVICE_UNROLL _Pragma("unroll")
#else
#define DEVICE_UNROLL
#endif

// ===== General Helpers ===============================================

// Maps indices from 2D -> 1D
template <int32_t stride>
__device__ __forceinline__ int32_t getFlatIdx(
    int32_t i,
    int32_t j
)
{ return i + j * stride; };
// Maps fixed steps in a flat index space to the corresponding steps in a 2D index space
template <
    int32_t flat_step,
    int32_t stride>
__device__ __forceinline__ void indexStep2D(
    int32_t& x,
    int32_t& y
)
{
    constexpr int32_t x_step  = flat_step % stride;
    constexpr int32_t y_step  = flat_step / stride;
    const bool overshot       = (x + x_step >= stride);
    x                        += x_step - (overshot ? stride : 0);
    y                        += y_step + (overshot ? 1 : 0);
}

// Rough-and-ready randomizer
__host__ __device__ __forceinline__ uint32_t hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Applies inclusive bounding clamps to any type with well-defined pairwise ordering
template <typename T>
__inline__ __host__ __device__ T clamp(
    T val,
    T min,
    T max
)
{
    if (val > max) {
        return max;
    } else if (val < min) {
        return min;
    } else {
        return val;
    }
}
__inline__ __host__ __device__ float det2D(const float4 M) { return M.x * M.w - M.y * M.z; }
__inline__ __host__ __device__ float4 matMul2D(
    const float4 A,
    const float4 B
)
{
    float4 C{0};
    C.x = A.x * B.x + A.y * B.z;
    C.y = A.x * B.y + A.y * B.w;
    C.z = A.z * B.x + A.w * B.z;
    C.w = A.z * B.y + A.w * B.w;
    return C;
}
template <typename T>
__device__ __forceinline__ T warpReduceMax(T val)
{
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xFFFFFFFF, val, offset);
        val     = fmaxf(val, other);
    }
    return val;
}
template <typename T>
__device__ __forceinline__ T warpReduceMin(T val)
{
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xFFFFFFFF, val, offset);
        val     = fminf(val, other);
    }
    return val;
}
template <typename T>
__device__ __forceinline__ T warpReduceSum(T val)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { val += __shfl_xor_sync(0xFFFFFFFF, val, offset); }
    return val;
}

// Fixed-order block reduction. The final result is in thread 0.
// Contains barriers - all threads in the block must call it.
template <
    int32_t WARPS,
    typename T,
    typename Op>
__device__ __forceinline__ T blockReduce(
    T v,
    T* s_scratch,
    Op op
);

// Graph node construction functions
#pragma warning(push)
#pragma warning(disable : 4505)
template <
    typename... Params,
    typename... Args>
cudaGraphNode_t addKernelNode(
    cudaGraph_t graph,
    std::initializer_list<cudaGraphNode_t> deps,
    void (*kernel)(Params...),
    const dim3 block,
    const dim3 grid,
    const size_t smem,
    const Args&... args
)
{
    static_assert(sizeof...(Params) == sizeof...(Args), "addKernelNode: wrong number of kernel arguments");
    static_assert(
        (std::is_convertible_v<const Args&, std::remove_cv_t<Params>> && ...),
        "addKernelNode: an argument is not convertible to the kernel's parameter type"
    );

    std::tuple<std::remove_cv_t<Params>...> values(args...); // Converted, correctly typed storage

    void* ptrs[sizeof...(Params) + 1] = {}; // +1 keeps the array legal for zero-parameter kernels
    std::apply(
        [&ptrs](auto&... v)
        {
            [[maybe_unused]] size_t k = 0;
            ((ptrs[k++] = static_cast<void*>(&v)), ...);
        },
        values
    );

    cudaKernelNodeParams p{};
    p.func           = reinterpret_cast<void*>(kernel);
    p.gridDim        = grid;
    p.blockDim       = block;
    p.sharedMemBytes = (unsigned int)smem;
    p.kernelParams   = ptrs;
    p.extra          = nullptr;

    cudaGraphNode_t node{};
    CUDACHECK(cudaGraphAddKernelNode(&node, graph, deps.begin(), deps.size(), &p));
    return node;
}

static cudaGraphNode_t addMemsetNode(
    cudaGraph_t graph,
    std::initializer_list<cudaGraphNode_t> deps,
    void* dst,
    uint32_t element_size,
    size_t num_elements
)
{
    cudaMemsetParams p{};
    p.dst         = dst;
    p.value       = 0u;
    p.pitch       = 0;            // Ignored when height == 1
    p.elementSize = element_size; // Size in bytes. be 1, 2 or 4
    p.width       = num_elements;
    p.height      = 1;

    cudaGraphNode_t n{};
    CUDACHECK(cudaGraphAddMemsetNode(&n, graph, deps.begin(), deps.size(), &p));
    return n;
}
// Copies num_elements elements of type T; the byte count is derived from sizeof(T)
template <typename T>
static cudaGraphNode_t addMemcpyNode(
    cudaGraph_t graph,
    std::initializer_list<cudaGraphNode_t> deps,
    T* dst,
    const T* src,
    size_t num_elements,
    cudaMemcpyKind kind
)
{
    cudaGraphNode_t n{};
    CUDACHECK(cudaGraphAddMemcpyNode1D(
        &n, graph, deps.begin(), deps.size(), dst, src, num_elements * sizeof(T), kind
    ));
    return n;
}
static void modifyKernelNode(
    cudaGraphExec_t exec,
    const cudaGraphNode_t& node,
    void* kernel,
    dim3 block,
    dim3 grid,
    size_t smem,
    void** argv
)
{
    cudaKernelNodeParams p{};
    p.func           = kernel;
    p.gridDim        = grid;
    p.blockDim       = block;
    p.sharedMemBytes = (unsigned)smem;
    p.kernelParams   = argv;
    p.extra          = nullptr;

    CUDACHECK(cudaGraphExecKernelNodeSetParams(exec, node, &p));
}
#pragma warning(pop)

// Translates toroidal --> Euclidean coords
template <int32_t dim>
__device__ __forceinline__ int32_t wrapX(
    const int32_t coord,
    const int2 seam
)
{
    const int32_t r = coord - seam.x;
    return (r < 0) ? r + dim : r;
}
template <int32_t dim>
__device__ __forceinline__ int32_t wrapY(
    const int32_t coord,
    const int2 seam
)
{
    const int32_t r = coord - seam.y;
    return (r < 0) ? r + dim : r;
}

// Translates Euclidean --> toroidal coords
template <int32_t dim>
__device__ __host__ __forceinline__ int32_t unwrapX(
    const int32_t coord,
    const int2 seam
)
{
    const int32_t r = coord + seam.x;
    return (r >= dim) ? r - dim : r;
}
template <int32_t dim>
__device__ __host__ __forceinline__ int32_t unwrapY(
    const int32_t coord,
    const int2 seam
)
{
    const int32_t r = coord + seam.y;
    return (r >= dim) ? r - dim : r;
}

// toroidal increment: wraps around if OOB in literal index space
template <int32_t dim>
__device__ __forceinline__ int32_t stepX(
    const int32_t x,
    const int32_t dx
)
{
    const int32_t r = x + dx;
    return (r < 0) ? r + dim : (r >= dim) ? r - dim : r;
}
template <int32_t dim>
__device__ __forceinline__ int32_t stepY(
    const int32_t y,
    const int32_t dy
)
{
    const int32_t r = y + dy;
    return (r < 0) ? r + dim : (r >= dim) ? r - dim : r;
}

// check Euclidean boundary on an axis from toroidal coord system
__device__ __forceinline__ bool crossesSeam(
    const int32_t src,
    const int32_t dst,
    const int32_t delta,
    const int32_t seam
)
{ return (delta != 0) && (((delta > 0) ? dst : src) == seam); }