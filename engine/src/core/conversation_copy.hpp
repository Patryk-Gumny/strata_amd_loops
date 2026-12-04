#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::core {
void conversation_checkpoint_join(const void* only);
/// Tests only (#6075): `hook(point)` runs at fixed points of an asynchronous checkpoint save (STRATA_CKPT_ASYNC), so a
/// test can force two savers on two threads into one order: 1 = the save is about to take the staging buffer, 2 = a
/// background copy is about to read it, 3 = the save has filled it and is about to start that copy.  nullptr (the
/// default, and always outside tests): nothing runs.
void conversation_checkpoint_test_hook(void (*hook)(int point));
}
namespace strata::core::conversation_detail {

/// The private copy streams and ordering events (below) belong to a thread, but a thread can be short-lived: the layer
/// split's later stages run each prompt chunk on a fresh std::async thread, and a checkpoint part is saved on it.  The
/// handles used to be created per thread and never destroyed, so every such thread left one stream and one event per
/// device behind - a few MiB of VRAM per long cold prompt on the later cards, until a stream could not be created any
/// more and the copy failed with "out of memory" (#3350, #3470).  Now a thread hands its handles back to a process-wide
/// pool when it ends and the next thread takes them: the number of handles is the number of threads copying at once.
/// The pool is leaked on purpose (a thread may end after the statics are gone).
struct CopyHandlePool {
    std::mutex mu;
    std::vector<std::vector<cudaStream_t>> streams;   // free ones, by device
    std::vector<std::vector<cudaEvent_t>> events;
    long streams_created = 0, events_created = 0;
};
inline CopyHandlePool& copy_handle_pool() {
    static CopyHandlePool* p = new CopyHandlePool;
    return *p;
}
/// How many streams / events the process has created for these copies (tests: it stays at the peak number of threads
/// copying at once, not at the number of threads that ever copied).
inline long copy_streams_created() {
    CopyHandlePool& p = copy_handle_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return p.streams_created;
}
inline long copy_events_created() {
    CopyHandlePool& p = copy_handle_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return p.events_created;
}
inline void copy_trace(const char* step, int dev, cudaError_t status = cudaSuccess) noexcept {
    static const bool enabled = [] { const char* e = std::getenv("STRATA_COPY_TRACE"); return e && e[0] == '1'; }();
    if (!enabled) return;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "strata copy: %lld us thread=%zu device=%d %s status=%d\n", (long long)us,
                 std::hash<std::thread::id>{}(std::this_thread::get_id()), dev, step, (int)status);
    std::fflush(stderr);
}
struct ThreadCopyHandles {
    std::vector<cudaStream_t> streams;   // by device, nullptr = none yet
    std::vector<cudaEvent_t> events;
    std::vector<unsigned char> pending; // queued work not yet known to have completed on this lease
    ThreadCopyHandles() = default;
    ThreadCopyHandles(const ThreadCopyHandles&) = delete;
    ThreadCopyHandles& operator=(const ThreadCopyHandles&) = delete;
    ~ThreadCopyHandles() noexcept {
        // Never hand a pending copy/event generation to another thread. This is
        // only a stream-local drain, and only for asynchronous copies that have
        // not already completed on this thread. No HIP call under the pool lock.
        int original = -1;
        bool switched = false;
        for (size_t d = 0; d < streams.size(); ++d) {
            if (!streams[d] || d >= pending.size() || !pending[d]) continue;
            if (!switched) { (void)cudaGetDevice(&original); switched = true; }
            copy_trace("lease drain begin", (int)d);
            auto e = cudaSetDevice((int)d);
            if (e == cudaSuccess) e = cudaStreamSynchronize(streams[d]);
            copy_trace("lease drain end", (int)d, e);
            if (e != cudaSuccess) {
                // Device/runtime error: do not make a possibly live or invalid
                // handle available to the next owner. The engine's error path
                // handles runtime failure; quarantine these handles until exit.
                std::fprintf(stderr, "strata copy: quarantining failed lease on device %zu (%d)\n", d, (int)e);
                streams[d] = nullptr;
                if (d < events.size()) events[d] = nullptr;
            }
        }
        if (switched && original >= 0) (void)cudaSetDevice(original);
        try {
            CopyHandlePool& p = copy_handle_pool();
            std::lock_guard<std::mutex> lk(p.mu);
            if (p.streams.size() < streams.size()) p.streams.resize(streams.size());
            if (p.events.size() < events.size()) p.events.resize(events.size());
            for (size_t d = 0; d < streams.size(); ++d)
                if (streams[d]) p.streams[d].push_back(streams[d]);
            for (size_t d = 0; d < events.size(); ++d)
                if (events[d]) p.events[d].push_back(events[d]);
        } catch (...) {
            // Destructors cannot propagate allocation failure. Handles not
            // returned to the pool remain quarantined (process lifetime).
            std::fprintf(stderr, "strata copy: unable to return a drained lease to pool\n");
        }
    }
};
inline ThreadCopyHandles& thread_copy_handles() {
    thread_local ThreadCopyHandles t;
    return t;
}

/// Conversation snapshot / checkpoint copies go through a private non-blocking stream of the current device
/// instead of the legacy (null) stream.  A plain cudaMemcpy is ordered against every blocking stream of the
/// device, and while another thread captures a graph on one (a drafter or a stage worker), HIP refuses it with
/// "operation would make the legacy stream depend on a capturing blocking stream".  The caller's contract is
/// unchanged: the device was synchronized before the copy (the copy itself is complete on return).
/// private_stream: this thread's stream on the current device: one a finished thread handed back, else a new one on
/// first use.
inline cudaError_t private_stream(cudaStream_t& s) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    auto& owner = thread_copy_handles();
    auto& streams = owner.streams;
    if (dev < 0) dev = 0;
    if ((size_t) dev >= streams.size()) streams.resize((size_t) dev + 1, nullptr);
    if ((size_t) dev >= owner.pending.size()) owner.pending.resize((size_t) dev + 1, 0);
    if (!streams[(size_t) dev]) {
        CopyHandlePool& p = copy_handle_pool();
        {
            std::lock_guard<std::mutex> lk(p.mu);
            if ((size_t) dev < p.streams.size() && !p.streams[(size_t) dev].empty()) {
                streams[(size_t) dev] = p.streams[(size_t) dev].back();
                p.streams[(size_t) dev].pop_back();
            }
        }
        if (!streams[(size_t) dev]) {
            copy_trace("stream create begin", dev);
            e = cudaStreamCreateWithFlags(&streams[(size_t) dev], cudaStreamNonBlocking);
            copy_trace("stream create end", dev, e);
            if (e != cudaSuccess) { streams[(size_t) dev] = nullptr; return e; }
            std::lock_guard<std::mutex> lk(p.mu);
            ++p.streams_created;
        } else copy_trace("stream reused", dev);
    }
    s = streams[(size_t) dev];
    return cudaSuccess;
}

/// #2409: true when a copy on `dev` from this thread needs no new stream: the thread has one, or a thread that ended left
/// one in the pool. false: the next copy creates one (a small device allocation, which can fail on a full card).
inline bool copy_stream_ready(int dev) {
    if (dev < 0) dev = 0;
    const std::vector<cudaStream_t>& streams = thread_copy_handles().streams;
    if ((size_t) dev < streams.size() && streams[(size_t) dev]) return true;
    CopyHandlePool& p = copy_handle_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return (size_t) dev < p.streams.size() && !p.streams[(size_t) dev].empty();
}

/// STRATA_TEST_COPY_FAIL_AT=N (tests only, #3350): the N-th snapshot / checkpoint copy of the process fails with
/// cudaErrorMemoryAllocation, as when a card has no memory left for the copy.  Unset: nothing.
inline long test_copy_fail_at() {
    static const long v = [] { const char* e = std::getenv("STRATA_TEST_COPY_FAIL_AT"); return e ? std::atol(e) : 0L; }();
    return v;
}

/// First thing a background copy thread does (STRATA_CKPT_ASYNC, STRATA_PARK_ASYNC): a thread the host creates
/// inherits the host's one CPU (strata/platform/aux_cpus.hpp), where its memcpys would take turns with the decode.
/// Wide first: the mask the aux placement keeps as this thread's own is the one restore() puts back (a request with
/// aux_cpus=0), and the host's one CPU must not be it.  Wide means the process's own CPU set from the start-up
/// (strata/platform/home_cpus.hpp: every CPU unless the engine placed itself on the card's NUMA node).  No output
/// depends on where a thread runs.
inline void background_thread_placement() {
#if defined(__linux__)
    strata::platform::widen_to_home();               // the kernel keeps the CPUs the cgroup allows
    strata::aux_cpus::pin_current_thread();          // (a no-op while the feature is off)
#endif
}

/// `queued`: the copy is only queued on the private stream, and the caller synchronizes the device (or orders a
/// later launch after it with order_after_queued) before anything reads the target or writes the source.
inline cudaError_t copy_nonblocking(void* dst, const void* src, size_t bytes, bool queued = false) {
    if (const long at = test_copy_fail_at(); at > 0) {
        static std::atomic<long> copies{0};
        if (++copies == at) return cudaErrorMemoryAllocation;
    }
    cudaStream_t s = nullptr;
    cudaError_t e = private_stream(s);
    if (e != cudaSuccess) return e;
    int dev = 0;
    e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    if (dev < 0) dev = 0;
    auto& pending = thread_copy_handles().pending[(size_t)dev];
    // Mark before issuing: on failure, a prior queued copy might still exist.
    pending = 1;
    copy_trace("copy enqueue begin", dev);
    e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s);
    copy_trace("copy enqueue end", dev, e);
    if (e != cudaSuccess || queued) return e;
    copy_trace("stream sync begin", dev);
    e = cudaStreamSynchronize(s);
    copy_trace("stream sync end", dev, e);
    if (e == cudaSuccess) pending = 0;
    core::progress_beat();   // #2049: a parked conversation is many of these; each one that lands is progress
    return e;
}

/// #2049 #2065 #1971: a host-to-host copy that tells the watchdog it is moving.  Parked state (the running
/// checkpoints, the K/V segments) sits in ordinary pageable memory for the whole session; when the OS has written
/// it to the pagefile, copying it back runs at the drive's page-in speed (measured in the reports: ~190 hard faults
/// a second, under 1 MB/s) and one memcpy of it stays silent past the 60 s limit, so the watchdog ended an engine
/// that was only slow.  One beat per 1 MiB slice keeps a copy that moves alive and still lets a real stall show.
/// STRATA_TEST_SLOW_COPY_US=N (tests only): every 1 MiB slice of a checkpoint copy takes N microseconds more, as when
/// the OS has paged the checkpoints out and each slice is read back from the drive.  Unset: no delay.
inline long test_slow_copy_us() {
    static const long v = [] { const char* e = std::getenv("STRATA_TEST_SLOW_COPY_US"); return e ? std::atol(e) : 0L; }();
    return v;
}

template<class T>
inline std::vector<T> copy_beating(const std::vector<T>& src) {
    std::vector<T> out;
    out.reserve(src.size());
    const size_t step = std::max<size_t>(1, ((size_t) 1 << 20) / sizeof(T));
    for (size_t at = 0; at < src.size(); at += step) {
        out.insert(out.end(), src.begin() + (std::ptrdiff_t) at,
                   src.begin() + (std::ptrdiff_t) std::min(src.size(), at + step));
        if (const long us = test_slow_copy_us(); us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
        core::progress_beat();
    }
    return out;
}

inline ConversationCheckpoint copy_checkpoint_beating(const ConversationCheckpoint& c) {
    ConversationCheckpoint o;
    o.ids = copy_beating(c.ids);
    o.imgs = copy_beating(c.imgs);
    o.gdn = copy_beating(c.gdn);
    o.dev_tag = c.dev_tag;   // the same bytes
    o.ple = copy_beating(c.ple);
    o.tails = copy_beating(c.tails);
    o.dead = copy_beating(c.dead);
    o.block_pos = copy_beating(c.block_pos);
    o.used = c.used;
    o.pinned = c.pinned;
    o.plan = c.plan;
    o.stage_parts.reserve(c.stage_parts.size());
    for (const auto& part : c.stage_parts) o.stage_parts.push_back(copy_checkpoint_beating(part));
    return o;
}

/// copy_beating into `out`'s storage (its capacity kept: a vector whose pages are in takes the copy without faults)
template<class V>
inline void assign_beating(V& out, const V& src) {
    out.clear();
    out.reserve(src.size());
    const size_t step = std::max<size_t>(1, ((size_t) 1 << 20) / sizeof(typename V::value_type));
    for (size_t at = 0; at < src.size(); at += step) {
        out.insert(out.end(), src.begin() + (std::ptrdiff_t) at,
                   src.begin() + (std::ptrdiff_t) std::min(src.size(), at + step));
        if (const long us = test_slow_copy_us(); us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
        core::progress_beat();
    }
}

/// copy_checkpoint_beating into `o`, a dropped checkpoint's storage (STRATA_CKPT_POOL): the same bytes
inline void copy_checkpoint_into(ConversationCheckpoint& o, const ConversationCheckpoint& c) {
    assign_beating(o.ids, c.ids);
    assign_beating(o.imgs, c.imgs);
    assign_beating(o.gdn, c.gdn);
    o.dev_tag = c.dev_tag;
    assign_beating(o.ple, c.ple);
    assign_beating(o.tails, c.tails);
    assign_beating(o.dead, c.dead);
    assign_beating(o.block_pos, c.block_pos);
    o.used = c.used;
    o.pinned = c.pinned;
    o.plan = c.plan;
    o.stage_parts.clear();
    for (const auto& part : c.stage_parts) o.stage_parts.push_back(copy_checkpoint_beating(part));
}

/// `storage` (optional): dropped checkpoints whose vectors the copies go into, taken from its back while it lasts
inline std::vector<ConversationCheckpoint> copy_checkpoints_beating(const std::vector<ConversationCheckpoint>& cs,
                                                                    std::vector<ConversationCheckpoint>* storage = nullptr) {
    for (const auto& c : cs) core::conversation_checkpoint_join(c.gdn.data());
    std::vector<ConversationCheckpoint> out;
    out.reserve(cs.size());
    for (const auto& c : cs) {
        if (storage != nullptr && !storage->empty()) {
            out.push_back(std::move(storage->back()));
            storage->pop_back();
            copy_checkpoint_into(out.back(), c);
        } else {
            out.push_back(copy_checkpoint_beating(c));
        }
    }
    return out;
}

/// Work queued on the legacy stream after this call starts after every copy this thread queued on the current
/// device's private stream (an event the legacy stream waits for; no host wait).
inline cudaError_t order_after_queued() {
    cudaStream_t s = nullptr;
    cudaError_t e = private_stream(s);
    if (e != cudaSuccess) return e;
    int dev = 0;
    e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    std::vector<cudaEvent_t>& events = thread_copy_handles().events;
    if (dev < 0) dev = 0;
    if ((size_t) dev >= events.size()) events.resize((size_t) dev + 1, nullptr);
    if (!events[(size_t) dev]) {
        CopyHandlePool& p = copy_handle_pool();
        {
            std::lock_guard<std::mutex> lk(p.mu);
            if ((size_t) dev < p.events.size() && !p.events[(size_t) dev].empty()) {
                events[(size_t) dev] = p.events[(size_t) dev].back();
                p.events[(size_t) dev].pop_back();
            }
        }
        if (!events[(size_t) dev]) {
            copy_trace("event create begin", dev);
            e = cudaEventCreateWithFlags(&events[(size_t) dev], cudaEventDisableTiming);
            copy_trace("event create end", dev, e);
            if (e != cudaSuccess) { events[(size_t) dev] = nullptr; return e; }
            std::lock_guard<std::mutex> lk(p.mu);
            ++p.events_created;
        }
    }
    copy_trace("event record begin", dev);
    e = cudaEventRecord(events[(size_t) dev], s);
    copy_trace("event record end", dev, e);
    if (e != cudaSuccess) return e;
    copy_trace("legacy wait enqueue begin", dev);
    e = cudaStreamWaitEvent(nullptr, events[(size_t) dev], 0);
    copy_trace("legacy wait enqueue end", dev, e);
    return e;
}

} // namespace strata::core::conversation_detail
