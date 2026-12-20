#include "runtime/prefix_cache.h"

#include <cuda_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>

#include "core/cuda_check.h"
#include "core/error.h"
#include "runtime/direct_io.h"
#include "runtime/prefix_storage.h"

namespace torch::runtime {

void PrefixOptions::reserve(std::vector<Reservation>& out) const {
    if (memory_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 2 ||
        disk_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 2)
        throw Error("The prefix cache size is too large.");
    if (directory.empty() != (disk_bytes == 0))
        throw Error("Give a private prefix disk directory and a positive disk limit together.");
    if (memory_bytes)
        out.push_back({"prefix checkpoints in memory", memory_bytes});
    if (disk_bytes)
        out.push_back({"prefix disk transfer buffers", PrefixDisk::staging_bytes});
}

struct PrefixCache::Impl {
    struct Blob {
        uint64_t size = 0, at = 0;
        std::shared_ptr<PrefixFile> file;
        bool memory() const { return size && !file; }
    };
    struct Saved {
        Blob state, rows;
    };
    // A slot's view: its model and draft layer, and its bit in PrefixEntry::live.
    struct Seat {
        model::Model& model;
        model::Draft* draft;
        uint32_t bit;
    };
    PrefixIndex index;
    std::map<PrefixKey, Saved> saved;
    std::vector<model::Model*> slots;  // by slot, for rows still live in another slot's KV cache
    int variants;
    uint64_t memory_cap, disk_cap;
    uint8_t* pool = nullptr;
    std::unique_ptr<PrefixDisk> disk;
    mutable std::mutex mutex;  // the slots' threads: everything here
    // The blocks slots are prefilling (a slot's bit, the ids), until they are saved or the request ends.
    struct Pending {
        uint32_t bit;
        std::vector<int32_t> ids;
    };
    std::vector<Pending> pending;
    std::condition_variable settled;
    // Tests only (tests/model/checkpoints.py, tier "damaged"): the parked rows of the checkpoint this many tokens long
    // are damaged on disk just before a restore reads them, so the restore must fall back to a shorter prefix.
    size_t damage_at = 0;

    Impl(model::Model& m, int n, const PrefixOptions& o)
        : variants(n), memory_cap(o.memory_bytes), disk_cap(o.disk_bytes) {
        if (disk_cap)
            disk = std::make_unique<PrefixDisk>(o.directory, m.stream());
        if (memory_cap)
            TORCH_CUDA_CHECK(cudaMalloc(&pool, memory_cap));
        if (const char* at = std::getenv("TORCH_TEST_DAMAGE_PREFIX_AT"))
            damage_at = std::strtoull(at, nullptr, 10);
    }
    ~Impl() {
        if (pool)
            cudaFree(pool);
    }

    DeviceRanges state(const Seat& s, size_t pos) const {
        DeviceRanges out{s.model.checkpoint_state()};
        if (s.draft) {
            out.push_back(s.model.checkpoint_residual());
            s.draft->checkpoint_rows(static_cast<int>(pos), variants, out);
        }
        return out;
    }
    DeviceRanges rows(const model::Model& m, PrefixKey key) const {
        const auto& e = index.entries.at(key);
        const auto base = e.block ? index.entries.at(e.block).ids.size() : 0;
        DeviceRanges out;
        m.checkpoint_rows(static_cast<int>(base), static_cast<int>(e.ids.size()), out);
        return out;
    }

    void drop(PrefixKey key) {
        for (auto i = index.entries.begin(); i != index.entries.end();) {
            if (i->first == key || i->second.block == key) {
                saved.erase(i->first);
                i = index.entries.erase(i);
            } else
                ++i;
        }
        for (auto& [_, e] : index.entries)
            if (!index.entries.contains(e.previous))
                e.previous = 0;
    }

    bool protected_by(PrefixKey key, PrefixKey a, PrefixKey b) const {
        const auto protects = [&](PrefixKey id) {
            return id && (id == key || (index.entries.contains(id) && index.entries.at(id).block == key));
        };
        return protects(a) || protects(b);
    }
    std::optional<uint64_t> gap(uint64_t size) const {
        if (size > memory_cap)
            return {};
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (const auto& [_, s] : saved)
            for (const auto* b : {&s.state, &s.rows})
                if (b->memory())
                    ranges.emplace_back(b->at, b->size);
        std::sort(ranges.begin(), ranges.end());
        uint64_t at = 0;
        for (auto [start, n] : ranges) {
            if (start - at >= size)
                return at;
            at = start + n;
        }
        return memory_cap - at >= size ? std::optional<uint64_t>{at} : std::nullopt;
    }
    uint64_t disk_used() const {
        uint64_t bytes = 0;
        for (const auto& [_, s] : saved)
            for (const auto* b : {&s.state, &s.rows})
                if (b->file)
                    bytes += page_ceil(b->size);
        return bytes;
    }

    Blob on_disk(const DeviceRanges& regions, PrefixKey a, PrefixKey b, PrefixKey moving = 0) {
        const uint64_t size = range_bytes(regions), used = page_ceil(size);
        if (!disk || used > disk_cap)
            return {};
        while (disk_used() > disk_cap - used) {
            const auto victim = index.victim([&](PrefixKey k) {
                if (protected_by(k, a, b) || protected_by(k, moving, 0))
                    return false;
                const auto& s = saved.at(k);
                return s.state.file || s.rows.file;
            });
            if (!victim)
                return {};
            drop(victim);
        }
        auto f = disk->write(regions);
        return f ? Blob{size, 0, std::move(f)} : Blob{};
    }

    Blob store(const Seat& seat, const DeviceRanges& regions, PrefixKey a, PrefixKey b) {
        const uint64_t size = range_bytes(regions);
        if (size <= memory_cap) {
            for (;;) {
                if (auto at = gap(size)) {
                    copy_device(regions, pool + *at, true, seat.model.stream());
                    return {size, *at, {}};
                }
                const auto victim = index.victim([&](PrefixKey k) {
                    if (protected_by(k, a, b))
                        return false;
                    const auto& s = saved.at(k);
                    return s.state.memory() || s.rows.memory();
                });
                if (!victim)
                    break;
                auto& s = saved.at(victim);
                bool moved = true;
                for (auto* blob : {&s.state, &s.rows}) {
                    if (!blob->memory())
                        continue;
                    auto next = on_disk({std::span(pool + blob->at, blob->size)}, a, b, victim);
                    if (!next.file) {
                        moved = false;
                        break;
                    }
                    *blob = std::move(next);
                }
                if (!moved)
                    drop(victim);
            }
        }
        return on_disk(regions, a, b);
    }

    bool read(const Seat& seat, const Blob& b, const DeviceRanges& regions) {
        if (range_bytes(regions) != b.size)
            return false;
        if (b.file)
            return disk->read(*b.file, regions);
        if (b.size)
            copy_device(regions, pool + b.at, false, seat.model.stream());
        return true;
    }

    // A prefix's rows from another slot whose KV cache still holds them: positions below a live prefix are never
    // written while that slot runs, and its next request parks them first, under `mutex`.
    bool copy_live(const Seat& seat, PrefixKey key, const DeviceRanges& to) {
        const uint32_t live = index.entries.at(key).live;
        for (size_t t = 0; t < slots.size(); ++t)
            if (live >> t & 1) {
                const DeviceRanges from = rows(*slots[t], key);
                for (size_t i = 0; i < from.size(); ++i)
                    TORCH_CUDA_CHECK(cudaMemcpyAsync(to[i].data(), from[i].data(), from[i].size(),
                                                     cudaMemcpyDeviceToDevice, seat.model.stream()));
                TORCH_CUDA_CHECK(cudaStreamSynchronize(seat.model.stream()));
                return true;
            }
        return false;
    }

    void park_others(const Seat& seat, PrefixKey target, PrefixStats& stats) {
        const std::span<const int32_t> retained =
            target ? std::span(index.entries.at(target).ids) : std::span<const int32_t>{};
        for (auto k : index.to_park(retained, seat.bit)) {
            if (!index.entries.contains(k))
                continue;
            auto& e = index.entries.at(k);
            if (e.live != seat.bit) {  // another slot's KV cache still holds the rows
                e.live &= ~seat.bit;
                continue;
            }
            auto& b = saved.at(k).rows;
            const auto regions = rows(seat.model, k);
            const uint64_t bytes = range_bytes(regions);
            if (bytes && !b.size) {
                b = store(seat, regions, target, k);
                if (!b.size) {
                    drop(k);
                    continue;
                }
                stats.parked_bytes += bytes;
            }
            index.entries.at(k).live = 0;
        }
    }

    size_t resume(const Seat& seat, std::span<const int32_t> prompt, size_t stable, PrefixStats& stats, size_t block,
                  std::unique_lock<std::mutex>& lock) {
        for (;;) {
            const auto key = index.match(prompt, std::min(stable, prompt.size() - 1));
            const size_t have = key ? index.entries.at(key).ids.size() : 0;
            finish(seat.bit);
            if (block > have) {  // this request will save a block: wait while another slot prefills it
                if (std::any_of(pending.begin(), pending.end(), [&](const Pending& p) {
                        return p.bit != seat.bit && p.ids.size() > have && starts_with_ids(prompt, p.ids);
                    })) {
                    settled.wait(lock);
                    continue;
                }
                pending.push_back({seat.bit, {prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(block)}});
            }
            {
                const auto on = seat.model.stream_lock();
                park_others(seat, key, stats);
            }
            if (!key) {
                if (seat.model.position())
                    seat.model.reset();
                return 0;
            }
            const auto start = std::chrono::steady_clock::now();
            auto& e = index.entries.at(key);
            auto tier = PrefixTier::arena;
            bool failed = false;
            seat.model.reclaim(static_cast<int>(e.ids.size()));  // lent rows hold experts until taken back
            for (auto k : {e.block, key}) {
                if (!k || (index.entries.at(k).live & seat.bit))
                    continue;
                const auto& b = saved.at(k).rows;
                tier = std::max(tier, b.file ? PrefixTier::disk : PrefixTier::memory);
                if (b.file && damage_at && index.entries.at(k).ids.size() == damage_at)
                    disk->damage(*b.file);
                const auto on = seat.model.stream_lock();
                const DeviceRanges to = rows(seat.model, k);
                if (!(b.size || !range_bytes(to) ? read(seat, b, to) : copy_live(seat, k, to))) {
                    drop(k);
                    failed = true;
                    break;
                }
                index.entries.at(k).live |= seat.bit;
            }
            if (failed) {
                continue;
            }
            const auto& b = saved.at(key).state;
            if (b.file)
                tier = PrefixTier::disk;
            bool restored = false;
            {
                const auto on = seat.model.stream_lock();
                restored = read(seat, b, state(seat, e.ids.size()));
            }
            if (!restored) {
                drop(key);
                continue;
            }
            seat.model.restore_checkpoint(e.ids);
            if (seat.draft && !seat.draft->block()) {  // a block drafter's rows are all restored
                std::vector<model::Drafted> ignored;
                for (int v = 0; v < variants; ++v)
                    seat.draft->run(v, static_cast<int>(e.ids.size()) - 1, prompt.subspan(e.ids.size(), 1), 0, ignored);
            }
            for (auto k : {e.block, key})
                if (k) {
                    saved.at(k).rows = {};
                    index.touch(k);
                }
            stats.tier = tier;
            stats.restore_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return e.ids.size();
        }
    }

    // The blocks a slot was prefilling are not awaited any more (saved, or the request is over).
    void finish(uint32_t bit, size_t saved_block = SIZE_MAX) {
        if (std::erase_if(pending, [&](const Pending& p) { return p.bit == bit && p.ids.size() <= saved_block; }))
            settled.notify_all();
    }

    void save(const Seat& seat, std::span<const int32_t> ids, PrefixKind kind) {
        if (kind == PrefixKind::block)  // saved or not, the others need not wait for it
            finish(seat.bit, ids.size());
        if (ids.empty() || ids.size() > static_cast<size_t>(seat.model.context()))
            return;
        PrefixKey previous = 0;
        for (auto& [k, e] : index.entries) {
            if (!starts_with_ids(ids, e.ids))
                continue;
            if (e.kind == kind && e.ids.size() == ids.size()) {
                e.live |= seat.bit;  // this slot's rows hold it too
                return;
            }
            if (kind == PrefixKind::turn && e.kind == PrefixKind::turn && e.ids.size() < ids.size() &&
                (!previous || e.ids.size() > index.entries.at(previous).ids.size()))
                previous = k;
        }
        const auto root = kind == PrefixKind::turn ? index.match(ids, ids.size(), true) : 0;
        const auto old = index.old_turn(previous);
        const auto key = index.insert(ids, kind, root, previous, seat.bit);
        auto& data = saved[key];
        {
            const auto on = seat.model.stream_lock();
            data.state = store(seat, state(seat, ids.size()), key, previous);
        }
        if (!data.state.size) {
            drop(key);
            return;
        }
        if (old && index.entries.contains(old))
            drop(old);
    }
};

PrefixCache::PrefixCache(model::Model& m, model::Draft* d, int n, const PrefixOptions& o)
    : impl_(std::make_shared<Impl>(m, n, o)), model_(m), draft_(d), slot_(1u << m.slot()) {
    impl_->slots.resize(static_cast<size_t>(m.slot()) + 1, nullptr);
    impl_->slots[static_cast<size_t>(m.slot())] = &m;
}
PrefixCache::PrefixCache(const PrefixCache& first, model::Model& m, model::Draft* d)
    : impl_(first.impl_), model_(m), draft_(d), slot_(1u << m.slot()) {
    const std::lock_guard lock(impl_->mutex);
    impl_->slots.resize(std::max(impl_->slots.size(), static_cast<size_t>(m.slot()) + 1), nullptr);
    impl_->slots[static_cast<size_t>(m.slot())] = &m;
}
PrefixCache::~PrefixCache() = default;

size_t PrefixCache::resume(std::span<const int32_t> prompt, size_t stable, PrefixStats& stats, size_t block) {
    std::unique_lock lock(impl_->mutex);
    return impl_->resume({model_, draft_, slot_}, prompt, stable, stats, block, lock);
}
void PrefixCache::finish() {
    const std::lock_guard lock(impl_->mutex);
    impl_->finish(slot_);
}
void PrefixCache::save(std::span<const int32_t> ids, PrefixKind kind) {
    const std::lock_guard lock(impl_->mutex);
    impl_->save({model_, draft_, slot_}, ids, kind);
}
void PrefixCache::evict() {
    const std::lock_guard lock(impl_->mutex);
    PrefixStats stats;
    const auto on = model_.stream_lock();
    impl_->park_others({model_, draft_, slot_}, 0, stats);
}
void PrefixCache::counts(PrefixStats& stats) const {
    const std::lock_guard lock(impl_->mutex);
    for (const auto& [_, s] : impl_->saved) {
        if (s.state.file || s.rows.file)
            ++stats.on_disk;
        else
            ++stats.in_memory;
    }
}
void PrefixCache::clear() {
    const std::lock_guard lock(impl_->mutex);
    impl_->saved.clear();
    impl_->index.entries.clear();
}

}  // namespace torch::runtime
