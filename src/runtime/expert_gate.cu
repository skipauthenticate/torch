#include "core/error.h"
#include "runtime/expert_gate.h"

namespace torch::runtime {
namespace {

constexpr unsigned long long kTimeoutNs = 2'000'000'000ull;
constexpr int kWarpSize = 32;

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

constexpr int kMaxExperts = 1024;                                  // the router's limit (kernels/moe)
constexpr int kRounds = (kGateSlots + kWarpSize - 1) / kWarpSize;  // routes a lane takes

// One warp, with no serial pass over the routes and no read of what it wrote: lane l takes routes l, l + 32 and l + 64.
// The unique experts are numbered in order of first appearance (a route's first appearance is the lowest route of its
// expert, its number the count of first appearances before it); the kernel looks each one up in the map, posts all
// misses in one request, and writes the tables from shared memory. Measured on the Orin (Qwen4 shapes, us a launch):
// 3.8 against 7.8 for the serial version at one column, 4.0 against 29.5 at eight.
__global__ void expert_gate_kernel(const int32_t* ids, int k, int columns, int layer, const uint8_t* const* map,
                                   int n_expert, GateTables out, Mailbox* mailbox, uint32_t* seq,
                                   unsigned long long* counters, unsigned long long* route_counts, const uint8_t* zeros,
                                   const int32_t* pos, uint32_t* last_use) {
    __shared__ int first[kMaxExperts];  // the first route of each routed expert
    __shared__ int8_t rank[kGateSlots * kGateColumns];
    __shared__ unsigned mask[kGateSlots];
    __shared__ int32_t unique[kGateSlots];
    __shared__ bool absent[kGateSlots];  // unique expert u is not resident
    __shared__ const uint8_t* table[3][kGateSlots];
    const int lane = threadIdx.x;
    const int routes = columns * k;
    const uint32_t stamp = static_cast<uint32_t>(*pos) + 1u;
    int id[kRounds];
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
        const int i = lane + kWarpSize * j;
        id[j] = i < routes ? ids[i] : -1;
    }
    for (int i = lane; i < kGateSlots * kGateColumns; i += kWarpSize)
        rank[i] = -1;
    for (int i = lane; i < kGateSlots; i += kWarpSize)
        mask[i] = 0;
#pragma unroll
    for (int j = 0; j < kRounds; ++j)
        if (id[j] >= 0)
            first[id[j]] = kGateSlots;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < kRounds; ++j)
        if (id[j] >= 0)
            atomicMin(&first[id[j]], lane + kWarpSize * j);
    __syncwarp();
    unsigned firsts[kRounds];      // bit l of round j: route l + 32 j is its expert's first
    int before[kRounds + 1] = {};  // first appearances before round j
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
        firsts[j] = __ballot_sync(0xffffffffu, id[j] >= 0 && first[id[j]] == lane + kWarpSize * j);
        before[j + 1] = before[j] + __popc(firsts[j]);
    }
    const int n = before[kRounds];
    int slot[kRounds];  // the unique index of each of the lane's routes
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
        slot[j] = 0;
        if (id[j] < 0)
            continue;
        const int f = first[id[j]], i = lane + kWarpSize * j;
        unsigned firsts_f = firsts[0];  // round f / 32's, by selects: an indexed read would go to local memory
        int before_f = 0;
#pragma unroll
        for (int m = 1; m < kRounds; ++m)
            if (f / kWarpSize == m)
                firsts_f = firsts[m], before_f = before[m];
        slot[j] = before_f + __popc(firsts_f & ((1u << f % kWarpSize) - 1u));
        rank[slot[j] * kGateColumns + i / k] = static_cast<int8_t>(i % k);
        atomicOr(&mask[slot[j]], 1u << (i / k));
        if (f == i)
            unique[slot[j]] = id[j];
        const int64_t e = static_cast<int64_t>(layer) * n_expert + id[j];
        atomicAdd(route_counts + e, 1ull);
        last_use[e] = stamp;  // lanes writing one entry write one value
    }
    __syncwarp();

    // Look up every unique expert; lane l takes experts l, l + 32 and l + 64.
    volatile Mailbox* box = mailbox;
    int misses = 0;  // the same in every lane
#pragma unroll
    for (int m = 0; m < kRounds; ++m) {
        const int u = m * kWarpSize + lane;
        bool miss = false;
        if (u < n) {
            const uint8_t* const* entry = map + (static_cast<int64_t>(layer) * n_expert + unique[u]) * 3;
            const uint8_t *gate = entry[0], *up = entry[1], *down = entry[2];  // one round trip
            miss = gate == nullptr;
            absent[u] = miss;
            if (!miss) {
                table[0][u] = gate, table[1][u] = up, table[2][u] = down;
                out.table[u] = gate, out.table[kGateSlots + u] = up, out.table[2 * kGateSlots + u] = down;
            }
        }
        const unsigned missed = __ballot_sync(0xffffffffu, miss);
        if (miss) {  // packed by order of unique index
            const int at = misses + __popc(missed & ((1u << lane) - 1));
            box->slot[at] = static_cast<uint32_t>(u);
            box->expert[at] = unique[u];
        }
        misses += __popc(missed);
    }
    for (int i = lane; i < kGateSlots * kGateColumns; i += kWarpSize)
        out.rank[i] = rank[i];
    for (int i = lane; i < kGateSlots; i += kWarpSize)
        out.columns[i] = static_cast<uint8_t>(mask[i]);
    __syncwarp();
    // Hits and misses per route: a unique expert counts once for every column that routed it.
    int miss_routes = 0;
#pragma unroll
    for (int j = 0; j < kRounds; ++j)
        miss_routes += __popc(__ballot_sync(0xffffffffu, id[j] >= 0 && absent[slot[j]]));
    if (lane == 0) {
        atomicAdd(counters, static_cast<unsigned long long>(routes - miss_routes));
        atomicAdd(counters + 1, static_cast<unsigned long long>(miss_routes));
        *out.count = n;
    }

    if (misses > 0) {
        bool ok = true;
        if (lane == 0) {
            const uint32_t request = ++*seq;
            box->layer = static_cast<uint32_t>(layer);
            box->count = static_cast<uint32_t>(misses);
            __threadfence_system();
            box->request_seq = request;  // published last
            __threadfence_system();
            const unsigned long long start = global_ns();
            while (box->done_seq != request) {
                if (global_ns() - start > kTimeoutNs) {
                    box->error = 1;
                    ok = false;
                    break;
                }
                __nanosleep(500);
            }
            __threadfence_system();
        }
        ok = __shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0;
        for (int i = lane; i < misses; i += kWarpSize) {
            const int u = static_cast<int>(box->slot[i]);
            for (int kind = 0; kind < 3; ++kind) {
                const uint8_t* p = ok ? box->data[i][kind] : zeros;
                table[kind][u] = p;
                out.table[kind * kGateSlots + u] = p;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
        if (id[j] < 0)
            continue;
        const int i = lane + kWarpSize * j;
        out.gate_routes[i] = table[0][slot[j]];
        out.up_routes[i] = table[1][slot[j]];
        out.down_routes[i] = table[2][slot[j]];
    }
}

// Bytes before the first 4-byte boundary and after the last one one by one, the 4-byte words between by every thread.
__global__ void copy_bytes_kernel(uint8_t* dst, const uint8_t* src, uint64_t n) {
    const uint64_t head =
        (4 - reinterpret_cast<uintptr_t>(src) % 4) % 4 < n ? (4 - reinterpret_cast<uintptr_t>(src) % 4) % 4 : n;
    const uint64_t words = (n - head) / 4, tail = head + words * 4;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t t = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t < head)
        dst[t] = src[t];
    if (t < n - tail)
        dst[tail + t] = src[tail + t];
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src + head);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst + head);
    for (uint64_t i = t; i < words; i += stride)
        d[i] = s[i];
}

}  // namespace

void copy_bytes(uint8_t* dst, const uint8_t* src, uint64_t n, cudaStream_t stream) {
    if (n > 0)
        copy_bytes_kernel<<<128, 256, 0, stream>>>(dst, src, n);
}

void expert_gate(const int32_t* ids, int k, int columns, int layer, const uint8_t* const* map, int n_expert,
                 const GateTables& out, Mailbox* mailbox, uint32_t* seq, unsigned long long* counters,
                 unsigned long long* route_counts, const uint8_t* zeros, const int32_t* pos, uint32_t* last_use,
                 cudaStream_t stream) {
    if (n_expert > kMaxExperts || columns * k > kGateSlots)
        throw Error("expert_gate takes at most 1,024 experts and 80 routes; this is a bug in the engine.");
    expert_gate_kernel<<<1, kWarpSize, 0, stream>>>(ids, k, columns, layer, map, n_expert, out, mailbox, seq, counters,
                                                    route_counts, zeros, pos, last_use);
}

}  // namespace torch::runtime
