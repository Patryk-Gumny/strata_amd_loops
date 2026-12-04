#pragma once
#include <filesystem>
#include <string>
#include <system_error>

namespace strata::program {
// Resolve once, before cache planning. Explicit profiles always win. Missing sidecars
// leave the pre-existing default untouched. The normal engine reader checks geometry.
inline bool select_loop_profile(std::string& profile, const std::string& adapter,
                                int passes, std::string& error) {
    if (!profile.empty() || adapter.empty()) return true;
    const int t = passes > 0 ? passes : 2;  // matches loop_adapter_load
    if (t < 2 || t > 8) return true;
    const std::string candidate = adapter + ".t" + std::to_string(t) + ".expert-profile.bin";
    std::error_code ec;
    const auto status = std::filesystem::status(candidate, ec);
    if (ec == std::errc::no_such_file_or_directory ||
        (!ec && !std::filesystem::exists(status))) return true;
    if (ec || !std::filesystem::is_regular_file(status)) {
        error = "cannot access loop expert profile " + candidate + (ec ? ": " + ec.message() : " (not a regular file)");
        return false;
    }
    profile = candidate;
    return true;
}
} // namespace strata::program
