// A stable, allocation-free grouping of a small verifier window's expert ids.
// This helper changes neither residency decisions nor router arithmetic.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core {

inline bool host_route_fast_enabled(const char* v) noexcept {
    return v && v[0] == '1' && v[1] == '\0';
}
inline bool host_route_fast_enabled() noexcept {
    static const bool on = host_route_fast_enabled(std::getenv("STRATA_HOST_ROUTE_FAST"));
    return on;
}

// Explicit per-feature overrides take precedence over the historical combined switch.
inline bool host_route_feature_enabled(const char* override_value, const char* combined) noexcept {
    return host_route_fast_enabled(override_value ? override_value : combined);
}
inline bool host_route_groups_enabled() noexcept {
    static const bool on = host_route_feature_enabled(std::getenv("STRATA_HOST_ROUTE_GROUPS"), std::getenv("STRATA_HOST_ROUTE_FAST"));
    return on;
}
inline bool host_route_quant_enabled() noexcept {
    static const bool on = host_route_feature_enabled(std::getenv("STRATA_HOST_ROUTE_QUANT"), std::getenv("STRATA_HOST_ROUTE_FAST"));
    return on;
}

template<int MaxEntries, int MaxExperts = 1024>
struct RouteGroupsFast {
    static_assert(MaxEntries > 0 && MaxEntries < 32767);
    static_assert(MaxExperts > 0);
    int16_t head[MaxEntries];       // first entry of each group, in first-occurrence order
    int16_t next[MaxEntries];       // next entry in the same group, in routing order; -1 is end
    int16_t count[MaxEntries];
    int groups = 0;

    // Small windows are cheaper to handle with the legacy scan. Unsupported dimensions or
    // invalid ids also fall back to the caller's old path, including its out-of-range diagnostics.
    bool build(const int32_t* ids, int64_t n, int64_t n_expert) noexcept {
        groups = 0;
        if (n < 20 || n > MaxEntries || n_expert <= 0 || n_expert > MaxExperts) return false;
        int16_t by_expert[MaxExperts], tail[MaxEntries];
        std::fill_n(by_expert, (std::size_t)n_expert, int16_t(-1));
        for (int i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) { groups = 0; return false; }
            int16_t& q = by_expert[e];
            if (q < 0) {
                q = (int16_t)groups++;
                head[q] = (int16_t)i;
                count[q] = 0;
            } else {
                next[tail[q]] = (int16_t)i;
            }
            tail[q] = (int16_t)i;
            next[i] = -1;
            ++count[q];
        }
        return true;
    }

    template<typename Fn>
    void visit(int first, Fn&& fn) const {
        for (int i = first; i >= 0; i = next[i]) fn(i);
    }
};

// A compact map of first-occurrence CPU misses, independent of routing weights.
// Entries are stable: their index is also the index of the asynchronous I/O state.
template<int MaxExperts = 1024>
struct CpuMissIndex {
    int16_t index[MaxExperts];
    bool build(const int32_t* ids, const int32_t* kind, int64_t n, int64_t ne,
               std::vector<int64_t>& misses) {
        if (ne <= 0 || ne > MaxExperts) return false;
        std::fill_n(index, static_cast<size_t>(ne), int16_t(-1));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (kind[i] != -1 || e < 0 || e >= ne || index[e] >= 0) continue;
            index[e] = static_cast<int16_t>(misses.size());
            misses.push_back(e);
        }
        return true;
    }
};

// Only the -1 entries actually consume a CPU activation. In particular -2 (the existing
// explicit tail-skip mode) and any GPU/peer/PCIe result do not use that activation.
inline bool route_token_needs_cpu(const int32_t* kind, int64_t k) noexcept {
    for (int64_t j = 0; j < k; ++j) if (kind[j] == -1) return true;
    return false;
}

} // namespace strata::core
