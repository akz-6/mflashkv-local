#pragma once

#include "mflash_io.hpp"

#include <array>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace mflash {

uint32_t crc32_bytes(const uint8_t* data, size_t len);

class TinyLFU {
public:
    explicit TinyLFU(uint32_t width_pow2 = 4096, uint32_t reset_interval = 8192);
    void record(uint64_t key);
    uint32_t estimate(uint64_t key) const;

private:
    void halve_all();
    uint32_t hash_i(uint64_t key, uint32_t i) const;

    uint32_t mask_;
    uint32_t reset_interval_;
    uint32_t ops_ = 0;
    std::array<std::vector<uint8_t>, 4> table_;
};

class ClassLRUCache {
public:
    explicit ClassLRUCache(uint32_t capacity_slots, uint32_t halflife_ops = 128);

    int32_t lookup(uint64_t key);
    int32_t admit(uint64_t key, uint64_t& evicted_key, bool& did_evict);
    void invalidate(uint64_t key);

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t rejections() const { return rejections_; }
    uint32_t size() const { return static_cast<uint32_t>(index_.size()); }
    double hit_rate() const;

private:
    struct Entry {
        uint64_t key  = 0;
        int32_t  slot = -1;
        uint8_t  cls  = 0;
    };

    uint32_t capacity_;
    uint32_t halflife_;
    uint32_t ops_ = 0;
    uint32_t next_free_slot_ = 0;
    std::vector<int32_t> free_slots_;

    std::array<std::list<Entry>, 8> classes_;
    std::unordered_map<uint64_t, std::pair<uint8_t, std::list<Entry>::iterator>> index_;
    TinyLFU lfu_;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t rejections_ = 0;
};

struct GandalfConfig {
    double   tbw_limit_tb        = 100.0;
    double   target_years        = 5.0;
    double   min_attention_score = 0.15;
    bool     drop_transient_gdn  = true;
    uint64_t daily_budget_bytes  = 0;
};

struct KvBlockMeta {
    uint64_t block_id         = 0;
    bool     is_gdn_transient = false;
    double   attention_score  = 0.0;
    uint32_t expected_reuses  = 0;
};

class GandalfAdmission {
public:
    explicit GandalfAdmission(const GandalfConfig& cfg = {});

    bool should_write_to_ssd(const KvBlockMeta& meta);
    void record_physical_write(uint64_t bytes);

    uint64_t admitted_blocks() const { return admitted_; }
    uint64_t rejected_blocks() const { return rejected_; }
    uint64_t budget_rejected_blocks() const { return budget_rejected_; }
    uint64_t bytes_written() const { return bytes_written_; }
    uint64_t daily_budget_bytes() const { return daily_budget_bytes_; }
    double   write_reduction_ratio() const;
    double   projected_lifespan_years(double daily_gb_written) const;

private:
    GandalfConfig cfg_;
    uint64_t daily_budget_bytes_ = 0;
    uint64_t admitted_           = 0;
    uint64_t rejected_           = 0;
    uint64_t budget_rejected_    = 0;
    uint64_t bytes_written_      = 0;
};

class MFlashKVStore {
public:
    static constexpr uint32_t kFlushChunkBytes = 256 * 1024;
    static constexpr uint32_t kBlocksPerFlush  = kFlushChunkBytes / kPageSize;

    MFlashKVStore(uint32_t vram_cache_slots, const GandalfConfig& gandalf_cfg = {});
    ~MFlashKVStore();

    MFlashKVStore(const MFlashKVStore&) = delete;
    MFlashKVStore& operator=(const MFlashKVStore&) = delete;

    bool init(const std::string& pool_path, uint64_t pool_size_bytes, std::string& err_out);
    void close();

    bool stage_kv_block(const KvBlockMeta& meta,
                        const uint8_t data[kPageSize],
                        bool& admitted_out,
                        std::string& err_out);

    bool flush_pending(std::string& err_out);

    bool fetch_kv_blocks(const std::vector<uint64_t>& block_ids,
                         uint32_t& cache_hits_out,
                         uint32_t& ssd_reads_out,
                         std::string& err_out);

    bool read_block_verified(uint64_t block_id,
                             uint8_t out_data[kPageSize],
                             bool& checksum_ok,
                             std::string& err_out);

    const ClassLRUCache& cache() const { return cache_; }
    const GandalfAdmission& admission() const { return admission_; }
    uint64_t ssd_blocks_stored() const { return block_to_lba_.size(); }
    uint64_t wrap_evictions() const { return wrap_evictions_; }

private:
    std::string pool_path_;
    uint64_t    pool_max_blocks_ = 0;
    uint64_t    next_lba_block_  = 0;
    uint64_t    wrap_evictions_  = 0;

    ClassLRUCache    cache_;
    GandalfAdmission admission_;
    MFlashIO         io_read_;

    void* write_handle_      = nullptr;
    void* aligned_flush_buf_ = nullptr;

    std::unordered_map<uint64_t, uint64_t> block_to_lba_;
    std::unordered_map<uint64_t, uint32_t> block_to_crc_;
    std::vector<uint64_t>                  lba_to_block_;
    std::vector<uint8_t>                   flush_buf_;
    std::vector<uint64_t>                  pending_ids_;
    std::vector<uint32_t>                  pending_crcs_;
};

}
