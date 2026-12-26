#include "mflash_kv.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mflash {

uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool init_done = false;
    if (!init_done) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init_done = true;
    }
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

TinyLFU::TinyLFU(uint32_t width_pow2, uint32_t reset_interval)
    : mask_(width_pow2 - 1), reset_interval_(reset_interval) {
    for (auto& row : table_) {
        row.assign(width_pow2, 0);
    }
}

uint32_t TinyLFU::hash_i(uint64_t key, uint32_t i) const {
    uint64_t x = key ^ (0x9E3779B97F4A7C15ULL * (i + 1));
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return static_cast<uint32_t>(x) & mask_;
}

void TinyLFU::record(uint64_t key) {
    for (uint32_t i = 0; i < 4; ++i) {
        uint8_t& c = table_[i][hash_i(key, i)];
        if (c < 15) ++c;
    }
    if (++ops_ >= reset_interval_) {
        halve_all();
        ops_ = 0;
    }
}

uint32_t TinyLFU::estimate(uint64_t key) const {
    uint8_t m = 255;
    for (uint32_t i = 0; i < 4; ++i) {
        m = std::min(m, table_[i][hash_i(key, i)]);
    }
    return m;
}

void TinyLFU::halve_all() {
    for (auto& row : table_) {
        for (uint8_t& c : row) c >>= 1;
    }
}

ClassLRUCache::ClassLRUCache(uint32_t capacity_slots, uint32_t halflife_ops)
    : capacity_(capacity_slots), halflife_(halflife_ops) {}

int32_t ClassLRUCache::lookup(uint64_t key) {
    lfu_.record(key);
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return -1;
    }
    ++hits_;
    uint8_t old_cls = it->second.first;
    auto list_it    = it->second.second;
    Entry e         = *list_it;
    classes_[old_cls].erase(list_it);

    uint8_t new_cls = (old_cls < 7) ? static_cast<uint8_t>(old_cls + 1) : 7;
    e.cls = new_cls;
    classes_[new_cls].push_front(e);
    it->second = { new_cls, classes_[new_cls].begin() };

    if (++ops_ >= halflife_) {
        for (int c = 7; c >= 1; --c) {
            if (!classes_[c].empty()) {
                Entry dem = classes_[c].back();
                classes_[c].pop_back();
                dem.cls = static_cast<uint8_t>(c - 1);
                classes_[c - 1].push_front(dem);
                index_[dem.key] = { dem.cls, classes_[c - 1].begin() };
                break;
            }
        }
        ops_ = 0;
    }
    return e.slot;
}

int32_t ClassLRUCache::admit(uint64_t key, uint64_t& evicted_key, bool& did_evict) {
    did_evict = false;
    auto existing = index_.find(key);
    if (existing != index_.end()) {
        return existing->second.second->slot;
    }

    if (!free_slots_.empty()) {
        int32_t slot = free_slots_.back();
        free_slots_.pop_back();
        Entry e{ key, slot, 0 };
        classes_[0].push_front(e);
        index_[key] = { 0, classes_[0].begin() };
        return slot;
    }

    if (next_free_slot_ < capacity_) {
        int32_t slot = static_cast<int32_t>(next_free_slot_++);
        Entry e{ key, slot, 0 };
        classes_[0].push_front(e);
        index_[key] = { 0, classes_[0].begin() };
        return slot;
    }

    int victim_cls = -1;
    for (int c = 0; c < 8; ++c) {
        if (!classes_[c].empty()) {
            victim_cls = c;
            break;
        }
    }
    if (victim_cls < 0) return -1;

    Entry victim = classes_[victim_cls].back();
    if (lfu_.estimate(key) < lfu_.estimate(victim.key)) {
        ++rejections_;
        return -1;
    }

    evicted_key = victim.key;
    did_evict   = true;
    int32_t slot = victim.slot;
    index_.erase(victim.key);
    classes_[victim_cls].pop_back();

    Entry e{ key, slot, 0 };
    classes_[0].push_front(e);
    index_[key] = { 0, classes_[0].begin() };
    return slot;
}

void ClassLRUCache::invalidate(uint64_t key) {
    auto it = index_.find(key);
    if (it == index_.end()) return;
    uint8_t cls = it->second.first;
    int32_t slot = it->second.second->slot;
    classes_[cls].erase(it->second.second);
    index_.erase(it);
    free_slots_.push_back(slot);
}

double ClassLRUCache::hit_rate() const {
    uint64_t tot = hits_ + misses_;
    return tot ? (static_cast<double>(hits_) / static_cast<double>(tot)) : 0.0;
}

GandalfAdmission::GandalfAdmission(const GandalfConfig& cfg) : cfg_(cfg) {
    if (cfg_.daily_budget_bytes > 0) {
        daily_budget_bytes_ = cfg_.daily_budget_bytes;
    } else {
        double days = std::max(1.0, cfg_.target_years * 365.0);
        double bytes_per_day = (cfg_.tbw_limit_tb * 1e12) / days;
        daily_budget_bytes_ = static_cast<uint64_t>(bytes_per_day);
    }
}

bool GandalfAdmission::should_write_to_ssd(const KvBlockMeta& meta) {
    if (cfg_.drop_transient_gdn && meta.is_gdn_transient) {
        ++rejected_;
        return false;
    }
    if (meta.attention_score < cfg_.min_attention_score && meta.expected_reuses < 2) {
        ++rejected_;
        return false;
    }
    uint64_t projected_bytes = (admitted_ + 1) * static_cast<uint64_t>(kPageSize);
    if (daily_budget_bytes_ > 0 && projected_bytes > daily_budget_bytes_) {
        ++rejected_;
        ++budget_rejected_;
        return false;
    }
    ++admitted_;
    return true;
}

void GandalfAdmission::record_physical_write(uint64_t bytes) {
    bytes_written_ += bytes;
}

double GandalfAdmission::write_reduction_ratio() const {
    uint64_t tot = admitted_ + rejected_;
    return tot ? (static_cast<double>(rejected_) / static_cast<double>(tot)) : 0.0;
}

double GandalfAdmission::projected_lifespan_years(double daily_gb_written) const {
    if (daily_gb_written <= 0.0) return 99.0;
    double tb_per_year = (daily_gb_written * 365.0) / 1000.0;
    return cfg_.tbw_limit_tb / tb_per_year;
}

MFlashKVStore::MFlashKVStore(uint32_t vram_cache_slots, const GandalfConfig& gandalf_cfg)
    : cache_(vram_cache_slots), admission_(gandalf_cfg) {
    flush_buf_.reserve(kFlushChunkBytes);
    pending_ids_.reserve(kBlocksPerFlush);
    pending_crcs_.reserve(kBlocksPerFlush);
}

MFlashKVStore::~MFlashKVStore() {
    close();
}

void MFlashKVStore::close() {
    io_read_.close();
    if (write_handle_) {
        CloseHandle(static_cast<HANDLE>(write_handle_));
        write_handle_ = nullptr;
    }
    if (aligned_flush_buf_) {
        VirtualFree(aligned_flush_buf_, 0, MEM_RELEASE);
        aligned_flush_buf_ = nullptr;
    }
}

bool MFlashKVStore::init(const std::string& pool_path, uint64_t pool_size_bytes, std::string& err_out) {
    close();
    pool_path_       = pool_path;
    pool_max_blocks_ = pool_size_bytes / kPageSize;
    next_lba_block_  = 0;
    wrap_evictions_  = 0;
    block_to_lba_.clear();
    block_to_crc_.clear();
    lba_to_block_.assign(static_cast<size_t>(pool_max_blocks_), 0);
    flush_buf_.clear();
    pending_ids_.clear();
    pending_crcs_.clear();

    if (!MFlashIO::preallocate_contiguous(pool_path_, pool_size_bytes, err_out)) {
        return false;
    }
    if (!io_read_.open_read_only(pool_path_, 128, kPageSize, err_out)) {
        return false;
    }

    HANDLE hW = CreateFileA(pool_path_.c_str(),
                            GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr,
                            OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING,
                            nullptr);
    if (hW == INVALID_HANDLE_VALUE) {
        err_out = "CreateFileA(write_handle) falhou";
        close();
        return false;
    }
    write_handle_ = hW;

    aligned_flush_buf_ = VirtualAlloc(nullptr, kFlushChunkBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!aligned_flush_buf_) {
        err_out = "VirtualAlloc(aligned_flush_buf) falhou";
        close();
        return false;
    }
    return true;
}

bool MFlashKVStore::stage_kv_block(const KvBlockMeta& meta,
                                   const uint8_t data[kPageSize],
                                   bool& admitted_out,
                                   std::string& err_out) {
    admitted_out = admission_.should_write_to_ssd(meta);
    if (!admitted_out) return true;

    pending_ids_.push_back(meta.block_id);
    pending_crcs_.push_back(crc32_bytes(data, kPageSize));
    flush_buf_.insert(flush_buf_.end(), data, data + kPageSize);

    if (pending_ids_.size() >= kBlocksPerFlush) {
        return flush_pending(err_out);
    }
    return true;
}

bool MFlashKVStore::flush_pending(std::string& err_out) {
    if (pending_ids_.empty()) return true;
    if (!write_handle_ || !aligned_flush_buf_) {
        err_out = "MFlashKVStore nao inicializado";
        return false;
    }

    const uint32_t n_blocks = static_cast<uint32_t>(pending_ids_.size());
    if (n_blocks > pool_max_blocks_) {
        err_out = "Lote pendente excede capacidade do pool";
        return false;
    }
    if (next_lba_block_ + n_blocks > pool_max_blocks_) {
        next_lba_block_ = 0;
    }

    const uint64_t write_offset = next_lba_block_ * kPageSize;
    const uint32_t write_bytes  = n_blocks * kPageSize;
    std::memcpy(aligned_flush_buf_, flush_buf_.data(), write_bytes);

    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(write_offset);
    if (!SetFilePointerEx(static_cast<HANDLE>(write_handle_), li, nullptr, FILE_BEGIN)) {
        err_out = "SetFilePointerEx(flush_pending) falhou";
        return false;
    }

    DWORD written = 0;
    BOOL ok = WriteFile(static_cast<HANDLE>(write_handle_), aligned_flush_buf_, write_bytes, &written, nullptr);
    if (!ok || written != write_bytes) {
        err_out = "WriteFile(flush_pending) falhou";
        return false;
    }

    for (uint32_t i = 0; i < n_blocks; ++i) {
        uint64_t lba = next_lba_block_ + i;
        uint64_t old_bid = lba_to_block_[static_cast<size_t>(lba)];
        if (old_bid != 0 && old_bid != pending_ids_[i]) {
            auto old_it = block_to_lba_.find(old_bid);
            if (old_it != block_to_lba_.end() && old_it->second == lba) {
                block_to_lba_.erase(old_it);
                block_to_crc_.erase(old_bid);
                cache_.invalidate(old_bid);
                ++wrap_evictions_;
            }
        }
        lba_to_block_[static_cast<size_t>(lba)] = pending_ids_[i];
        block_to_lba_[pending_ids_[i]] = lba;
        block_to_crc_[pending_ids_[i]] = pending_crcs_[i];
    }

    next_lba_block_ += n_blocks;
    admission_.record_physical_write(write_bytes);

    flush_buf_.clear();
    pending_ids_.clear();
    pending_crcs_.clear();
    return true;
}

bool MFlashKVStore::fetch_kv_blocks(const std::vector<uint64_t>& block_ids,
                                    uint32_t& cache_hits_out,
                                    uint32_t& ssd_reads_out,
                                    std::string& err_out) {
    cache_hits_out = 0;
    ssd_reads_out  = 0;

    std::vector<IoRequest> reqs;
    reqs.reserve(block_ids.size());

    for (uint64_t bid : block_ids) {
        int32_t slot = cache_.lookup(bid);
        if (slot >= 0) {
            ++cache_hits_out;
            continue;
        }
        auto it = block_to_lba_.find(bid);
        if (it == block_to_lba_.end()) continue;

        uint32_t buf_idx = static_cast<uint32_t>(reqs.size());
        if (buf_idx >= io_read_.slot_count()) {
            if (!io_read_.submit_read_batch_sync(reqs, err_out)) return false;
            ssd_reads_out += static_cast<uint32_t>(reqs.size());
            reqs.clear();
            buf_idx = 0;
        }
        reqs.push_back({ it->second * kPageSize, kPageSize, buf_idx, 0, bid });

        uint64_t evicted = 0;
        bool did_evict = false;
        cache_.admit(bid, evicted, did_evict);
    }

    if (!reqs.empty()) {
        if (!io_read_.submit_read_batch_sync(reqs, err_out)) return false;
        ssd_reads_out += static_cast<uint32_t>(reqs.size());
    }
    return true;
}

bool MFlashKVStore::read_block_verified(uint64_t block_id,
                                        uint8_t out_data[kPageSize],
                                        bool& checksum_ok,
                                        std::string& err_out) {
    checksum_ok = false;
    auto it = block_to_lba_.find(block_id);
    if (it == block_to_lba_.end()) {
        err_out = "block_id nao encontrado no pool SSD";
        return false;
    }

    std::vector<IoRequest> req(1);
    req[0] = { it->second * kPageSize, kPageSize, 0, 0, block_id };
    if (!io_read_.submit_read_batch_sync(req, err_out)) {
        return false;
    }

    const auto* src = static_cast<const uint8_t*>(io_read_.buffer_ptr(0));
    std::memcpy(out_data, src, kPageSize);
    uint32_t actual_crc = crc32_bytes(out_data, kPageSize);
    auto crc_it = block_to_crc_.find(block_id);
    checksum_ok = (crc_it != block_to_crc_.end() && crc_it->second == actual_crc);
    return true;
}

}
