// Saved prompt boundaries for one engine, shared by its slots (model::Options::slots): one index, memory pool and disk,
// while each slot's KV cache holds the rows of the prefixes it ran. The memory reservation is made before the model
// chooses its experts.
#pragma once

#include <filesystem>
#include <memory>

#include "core/prefix_index.h"
#include "model/draft.h"
#include "model/model.h"

namespace torch::runtime {

struct PrefixOptions {
    uint64_t memory_bytes = 0, disk_bytes = 0;
    std::filesystem::path directory;
    bool enabled() const { return memory_bytes || (!directory.empty() && disk_bytes); }
    void reserve(std::vector<Reservation>& reservations) const;
};

enum class PrefixTier { none, arena, memory, disk };
struct PrefixStats {
    PrefixTier tier = PrefixTier::none;
    double restore_seconds = 0;
    uint64_t parked_bytes = 0;
    int in_memory = 0, on_disk = 0;
};

class PrefixCache {
public:
    PrefixCache(model::Model& model, model::Draft* draft, int variants, const PrefixOptions& options);
    // The cache of first, for another slot's model and draft layer. Calls on the slots' caches may come from their
    // threads at once.
    PrefixCache(const PrefixCache& first, model::Model& model, model::Draft* draft);
    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    ~PrefixCache();
    // `block`: the end of the longest block checkpoint the request saves (0: none). While another slot prefills a
    // block that this prompt starts with, longer than what is saved, this waits for it, so requests that start at once
    // with the same tools prefill them once.
    size_t resume(std::span<const int32_t> prompt, size_t stable, PrefixStats& stats, size_t block = 0);
    void save(std::span<const int32_t> ids, PrefixKind kind);
    // The request is over: other slots stop waiting for the blocks it was going to save.
    void finish();
    void counts(PrefixStats& stats) const;
    // Before the slot's KV rows are given away (paged KV): the prefixes only its cache holds are parked (or dropped
    // when there is no room). Only while the slot runs no request.
    void evict();
    void clear();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    model::Model& model_;
    model::Draft* draft_;
    uint32_t slot_;  // its bit in PrefixEntry::live
};

}  // namespace torch::runtime
