#include "strata/core/routing_trace.hpp"
#include <cstring>
int main() {
    using namespace strata::core;
    auto* f = std::tmpfile();
    if (!f) return 1;
    RoutingTraceRecord r{RoutingPhase::Verify,16,1,0,42,2,2,4};
    int32_t ids[]{0,1,2,3}, slots[]{-1,0,1,-1};
    float weights[]{0.5f,0.5f,0.25f,0.75f};
    std::string err;
    if (!write_route_trace_record(f,r,ids,weights,slots,err)) return 2;
    if (std::ftell(f)!=92) return 3;
    std::rewind(f);
    unsigned char h[44];
    if (std::fread(h,1,44,f)!=44 || std::memcmp(h,"RTR1",4) || h[4]!=1 || h[8]!=16 || h[12]!=1 || h[20]!=42 || h[40]!=3) return 4;
    ids[0]=4;
    if (write_route_trace_record(f,r,ids,weights,slots,err)) return 5;
    std::fclose(f);
    return 0;
}
