#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace warm_tp3 {
struct Shard {
    unsigned query_first, query_rows;
    unsigned compress_first, compress_rows;
    unsigned slot_first, slots;
    bool reads_previous, publishes_pending;

    constexpr unsigned packet_bytes() const {
        return slots * (288 + 68) + (publishes_pending ? 4100 : 0);
    }
};
// Locations for queries and compressor inputs are relative to the slab.
// Locations in the two caches are absolute. The high bound is exclusive.
// A zero-row partition issues no GPU work and no zero-length allocation.
inline std::array<Shard,3> plan(unsigned pos, unsigned rows, unsigned ratio) {
    if (!rows || rows>1024 || pos>262144-rows || (ratio!=1 && ratio!=2))
        throw std::invalid_argument("invalid prefill slab");
    unsigned edge=rows>=96 ? 32*((rows+48)/96) : rows/3;
    const unsigned cuts[4]={0,edge,rows-edge,rows};
    unsigned boundary[4]={pos,0,0,pos+rows};
    for(unsigned i=1;i<3;i++) {
        const unsigned p=pos+cuts[i];
        boundary[i]=std::max(pos,p-p%ratio);
    }
    std::array<Shard,3> s{};
    for(unsigned i=0;i<3;i++){
        const auto a=boundary[i], b=boundary[i+1];
        s[i]={cuts[i],cuts[i+1]-cuts[i],a-pos,b-a,a/ratio,b/ratio-a/ratio,
              a!=b && a%ratio!=0, a!=b && b%ratio!=0};
    }
    return s;
}
}
