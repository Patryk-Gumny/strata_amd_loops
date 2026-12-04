// Extended routing diagnostics for calibration. Independent of the legacy
// --dump-routing ABI: a record is one physical layer visit, with an explicit
// phase/pass and the actual post-router IDs. No GPU/runtime dependencies here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace strata::core {

enum class RoutingPhase : uint32_t { Prefill = 0, Verify = 1 };
struct RoutingTraceRecord {
    RoutingPhase phase;
    int32_t layer, pass, device;
    int64_t position;
    uint32_t rows, top_k, experts;
};

inline constexpr uint32_t kRouteTraceWeights = 1;
// Snapshot of the local device's physical expert -> slot table at routing time
// (first group of a verify window). Not a claim about peer or CPU dispatch.
inline constexpr uint32_t kRouteTraceLocalSlots = 2;
inline constexpr size_t kRouteTraceMaxEntries = size_t{1} << 24;

inline bool route_trace_shape_valid(const RoutingTraceRecord& r) noexcept {
    return (r.phase == RoutingPhase::Prefill || r.phase == RoutingPhase::Verify) &&
           r.layer >= 0 && r.pass >= 0 && r.device >= 0 && r.position >= 0 &&
           r.rows > 0 && r.top_k > 0 && r.top_k <= r.experts && r.experts <= 65536 &&
           size_t(r.rows) <= kRouteTraceMaxEntries / r.top_k;
}

// RTR1 records are little endian: magic, phase, layer, pass, device, position,
// rows, top_k, experts, flags; row-major int32 IDs, float32 weights, and an
// optional experts-wide int32 local slot table. These engines run on little
// endian hosts; explicitly serialize the header to avoid native struct padding.
inline bool write_route_trace_record(std::FILE* f, const RoutingTraceRecord& r,
                                    const int32_t* ids, const float* weights,
                                    const int32_t* local_slots, std::string& err) {
    static_assert(sizeof(int32_t) == 4 && sizeof(float) == 4);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "routing trace payload requires little endian");
#endif
    if (!f || !ids || !weights || !route_trace_shape_valid(r)) {
        err = "extended routing trace: invalid record shape or buffer"; return false;
    }
    const size_t n = size_t(r.rows) * r.top_k;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || uint32_t(ids[i]) >= r.experts) {
            err = "extended routing trace: routed expert ID out of range"; return false;
        }
    }
    unsigned char header[44] = {'R', 'T', 'R', '1'};
    auto u32 = [&](size_t at, uint32_t v) {
        for (unsigned j = 0; j < 4; ++j) header[at+j] = static_cast<unsigned char>(v >> (8*j));
    };
    u32(4, static_cast<uint32_t>(r.phase));
    u32(8, static_cast<uint32_t>(r.layer));
    u32(12, static_cast<uint32_t>(r.pass));
    u32(16, static_cast<uint32_t>(r.device));
    const uint64_t pos = static_cast<uint64_t>(r.position);
    u32(20, static_cast<uint32_t>(pos)); u32(24, static_cast<uint32_t>(pos >> 32));
    u32(28, r.rows); u32(32, r.top_k); u32(36, r.experts);
    u32(40, kRouteTraceWeights | (local_slots ? kRouteTraceLocalSlots : 0));
    if (std::fwrite(header, 1, sizeof header, f) != sizeof header ||
        std::fwrite(ids, sizeof(*ids), n, f) != n ||
        std::fwrite(weights, sizeof(*weights), n, f) != n ||
        (local_slots && std::fwrite(local_slots, sizeof(*local_slots), r.experts, f) != r.experts) ||
        std::fflush(f) != 0) {
        err = "extended routing trace: write/flush failed"; return false;
    }
    return true;
}

// Resolved after CLI parsing, before any graph capture. No allocation, I/O or
// locking on the ordinary trace-disabled execution path.
inline bool route_trace_enabled() noexcept {
    static const bool on = [] {
        const char* p = std::getenv("STRATA_ROUTING_EXTENDED");
        return p && p[0];
    }();
    return on;
}

class RoutingTraceWriter {
public:
    explicit RoutingTraceWriter(RoutingPhase phase) : phase_(phase) {}
    ~RoutingTraceWriter() { if (file_) std::fclose(file_); }
    RoutingTraceWriter(const RoutingTraceWriter&) = delete;
    RoutingTraceWriter& operator=(const RoutingTraceWriter&) = delete;

    bool write(const RoutingTraceRecord& r, const int32_t* ids, const float* weights,
               const int32_t* slots, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        if (failed_ || r.phase != phase_) {
            err = "extended routing trace: writer is failed or phase differs"; return false;
        }
        if (!file_) {
            const char* prefix = std::getenv("STRATA_ROUTING_EXTENDED");
            if (!prefix || !prefix[0]) { err = "extended routing trace: missing output prefix"; return false; }
            const std::string path = std::string(prefix) +
                (phase_ == RoutingPhase::Prefill ? ".prefill.rtrace" : ".verify.rtrace");
            file_ = std::fopen(path.c_str(), "wb");
            if (!file_) {
                failed_ = true; err = "extended routing trace: cannot open " + path; return false;
            }
        }
        if (!write_route_trace_record(file_, r, ids, weights, slots, err)) {
            failed_ = true; return false;
        }
        return true;
    }
private:
    RoutingPhase phase_;
    std::mutex mu_;
    std::FILE* file_ = nullptr;
    bool failed_ = false;
};

inline RoutingTraceWriter& routing_trace_writer(RoutingPhase phase) {
    // Separate files avoid interleaving between prefill and verify, even when
    // those components are linked into separate backend libraries.
    if (phase == RoutingPhase::Prefill) {
        static RoutingTraceWriter writer(RoutingPhase::Prefill); return writer;
    }
    static RoutingTraceWriter writer(RoutingPhase::Verify); return writer;
}

} // namespace strata::core
