#pragma once
#include <arpa/inet.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <net/if.h>

namespace link_config {
inline const char* required(const char* key) {
    const char* value = std::getenv(key);
    if (!value || !value[0]) {
        std::fprintf(stderr, "Missing %s\n", key);
        std::exit(22);
    }
    return value;
}
inline const char* nic(unsigned rank, int link) {
    const char* value = required(rank == 1 && link ? "WM_IFACE_1" : "WM_IFACE_0");
    if (std::strlen(value) >= IFNAMSIZ) std::exit(22);
    return value;
}
inline in_addr_t address(bool peer, int link) {
    const char* key = peer ? (link ? "WM_LEAF_1" : "WM_LEAF_0")
                           : (link ? "WM_HUB_1" : "WM_HUB_0");
    in_addr ipv4{};
    if (inet_pton(AF_INET, required(key), &ipv4) != 1 ||
        ipv4.s_addr == INADDR_ANY || ipv4.s_addr == INADDR_BROADCAST) {
        std::fprintf(stderr, "Invalid IPv4 address for %s\n", key);
        std::exit(22);
    }
    return ipv4.s_addr;
}
}
