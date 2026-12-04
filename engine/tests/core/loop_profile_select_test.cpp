#include "strata/program/loop_profile.hpp"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

int main() {
    namespace fs = std::filesystem;
    using strata::program::select_loop_profile;
    const auto root = fs::temp_directory_path() / ("strata_loop_profile_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    const auto adapter = (root / "adapter with spaces.safetensors").string();
    const auto t2 = adapter + ".t2.expert-profile.bin";
    const auto t3 = adapter + ".t3.expert-profile.bin";
    std::string err, p;
    auto check = [&](bool ok) { if (!ok) { fs::remove_all(root); std::cerr << "selector check failed: " << err << '\n'; std::exit(1); } };
    check(select_loop_profile(p,adapter,0,err) && p.empty());
    std::ofstream(t2).put('x'); std::ofstream(t3).put('x');
    check(select_loop_profile(p,"",2,err) && p.empty());
    check(select_loop_profile(p,adapter,1,err) && p.empty());
    p="explicit.bin"; check(select_loop_profile(p,adapter,2,err) && p=="explicit.bin");
    p.clear(); check(select_loop_profile(p,adapter,0,err) && p==t2);
    p.clear(); check(select_loop_profile(p,adapter,2,err) && p==t2);
    p.clear(); check(select_loop_profile(p,adapter,3,err) && p==t3);
    p.clear(); check(select_loop_profile(p,adapter,4,err) && p.empty());
    p.clear(); check(select_loop_profile(p,adapter,9,err) && p.empty());
    fs::remove(t2); fs::create_directory(t2);
    check(!select_loop_profile(p,adapter,2,err) && p.empty());
    fs::remove_all(root);
    std::cout << "loop_profile_select_test: OK\n";
}
