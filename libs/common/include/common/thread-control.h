#pragma once

#if defined(__CUDACC__)
#error "Host-only header: do not include from .cu translation units"
#endif

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdint.h>

#pragma warning(push)
#pragma warning(disable : 4324) // Stops the compiler from warning about the padding

enum class Status : int32_t
{
    NEUTRAL = 0,
    READY   = 1,
    EXIT    = -1,
};

// Atomic wrapper for the Status enum class. Owned by the master thread, used by workers to signal their
// current status to the master.
struct alignas(64) ThreadSlot
{
    std::atomic<Status> status = Status::NEUTRAL;
    Status load() const { return status.load(); }
    void store(Status s) { status.store(s); }
    bool operator==(const Status rhs) const { return (status.load() == rhs); }
};
#pragma warning(pop)

struct Bell
{
    std::mutex m;
    std::condition_variable cv;
    uint64_t board = 0;

    void ring()
    {
        std::lock_guard lk(m);
        ++board;
        cv.notify_one();
    }
};
