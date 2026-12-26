#include "mflash_cuda_pipe.hpp"
#include "mflash_gguf.hpp"
#include "mflash_io.hpp"
#include "mflash_kv.hpp"
#include "mflash_prefetch.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* label) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << label << "\n";
    }
}

static void test_crc32() {
    const char* s = "123456789";
    uint32_t crc = mflash::crc32_bytes(reinterpret_cast<const uint8_t*>(s), 9);
    check(crc == 0xCBF43926U, "crc32 standard vector 123456789");

    uint32_t empty_crc = mflash::crc32_bytes(nullptr, 0);
    check(empty_crc == 0U, "crc32 empty buffer");

    uint8_t buf[64]{};
    buf[10] = 0xAB;
    uint32_t c1 = mflash::crc32_bytes(buf, sizeof(buf));
    buf[10] ^= 0x01;
    uint32_t c2 = mflash::crc32_bytes(buf, sizeof(buf));
    check(c1 != c2, "crc32 detects single bit flip");
}

static void test_tinylfu_and_class_lru() {
    mflash::TinyLFU lfu(1024, 256);
    for (int i = 0; i < 10; ++i) lfu.record(42);
    check(lfu.estimate(42) >= 10, "TinyLFU counts repeated key");
    check(lfu.estimate(99999) == 0, "TinyLFU cold key is zero");

    mflash::ClassLRUCache cache(4, 16);
    uint64_t evicted = 0;
    bool did_evict = false;

    for (uint64_t k = 1; k <= 4; ++k) {
        check(cache.lookup(k) == -1, "cold lookup misses");
        int32_t slot = cache.admit(k, evicted, did_evict);
        check(slot >= 0 && !did_evict, "initial admit fills capacity");
    }
    check(cache.size() == 4, "cache size matches capacity");

    for (int i = 0; i < 5; ++i) {
        check(cache.lookup(1) >= 0, "hot key 1 hits");
        check(cache.lookup(2) >= 0, "hot key 2 hits");
    }

    cache.invalidate(3);
    check(cache.size() == 3, "invalidate shrinks cache");
    check(cache.lookup(3) == -1, "invalidated key misses");

    int32_t reused = cache.admit(99, evicted, did_evict);
    check(reused >= 0 && !did_evict, "freed slot is reused without eviction");
    check(cache.size() == 4, "cache restored to capacity");
}

static void test_gandalf_tbw_guard() {
    mflash::GandalfConfig cfg;
    cfg.tbw_limit_tb        = 100.0;
    cfg.target_years        = 5.0;
    cfg.min_attention_score = 0.25;
    cfg.drop_transient_gdn  = true;
    cfg.daily_budget_bytes  = 3 * mflash::kPageSize;

    mflash::GandalfAdmission g(cfg);

    mflash::KvBlockMeta gdn{ 1, true, 0.99, 10 };
    check(!g.should_write_to_ssd(gdn), "Gandalf drops transient GDN block");

    mflash::KvBlockMeta low_qsa{ 2, false, 0.10, 1 };
    check(!g.should_write_to_ssd(low_qsa), "Gandalf drops low-attention single-use block");

    mflash::KvBlockMeta good_qsa{ 3, false, 0.80, 3 };
    check(g.should_write_to_ssd(good_qsa), "Gandalf admits high-attention block 1");
    check(g.should_write_to_ssd(good_qsa), "Gandalf admits high-attention block 2");
    check(g.should_write_to_ssd(good_qsa), "Gandalf admits high-attention block 3");
    check(!g.should_write_to_ssd(good_qsa), "Gandalf enforces daily TBW hard budget");
    check(g.budget_rejected_blocks() == 1, "Gandalf tracks budget rejection count");
    check(g.projected_lifespan_years(50.0) > 5.0, "Gandalf lifespan calculation reasonable");
}

static void test_ioring_validation_and_external_arena() {
    std::string tmp = (fs::temp_directory_path() / "mflash_unit_io.bin").string();
    struct Cleaner {
        std::string p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } clean{ tmp };

    std::string err;
    constexpr uint64_t kBytes = 256 * 1024;
    check(mflash::MFlashIO::preallocate_contiguous(tmp, kBytes, err), "preallocate 256 KiB");

    mflash::MFlashIO io;
    check(io.open_read_only(tmp, 8, mflash::kPageSize, err), "open_read_only succeeds");
    check(io.slot_count() == 8 && io.slot_size() == mflash::kPageSize, "slot geometry matches");

    std::vector<mflash::IoRequest> bad_align = { { 123, mflash::kPageSize, 0, 0, 1 } };
    check(!io.submit_read_batch_sync(bad_align, err), "rejects unaligned offset");

    std::vector<mflash::IoRequest> bad_slot = { { 0, mflash::kPageSize, 99, 0, 1 } };
    check(!io.submit_read_batch_sync(bad_slot, err), "rejects out-of-range buf_index");

    std::vector<mflash::IoRequest> good_req = { { 4096, mflash::kPageSize, 0, 0, 7 } };
    check(io.submit_read_batch_sync(good_req, err), "aligned read succeeds");
    const auto* p = static_cast<const uint8_t*>(io.buffer_ptr(0));
    check(p != nullptr && p[0] == 0xA5 && p[4095] == 0xA5, "read bytes match preallocated pattern");
    io.close();

    void* ext = VirtualAlloc(nullptr, 4 * mflash::kPageSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    check(ext != nullptr, "VirtualAlloc external arena");
    if (ext) {
        std::memset(ext, 0, 4 * mflash::kPageSize);
        check(io.open_read_only_external(tmp, ext, 4, mflash::kPageSize, err), "open_read_only_external succeeds");
        check(io.capabilities().external_buffer, "capabilities reports external_buffer=true");
        check(io.submit_read_batch_sync(good_req, err), "external arena read succeeds");
        const auto* ep = static_cast<const uint8_t*>(ext);
        check(ep[0] == 0xA5 && ep[4095] == 0xA5, "external arena received NVMe bytes directly");
        io.close();
        VirtualFree(ext, 0, MEM_RELEASE);
    }
}

static void test_kv_store_crc_and_wraparound() {
    std::string pool = (fs::temp_directory_path() / "mflash_unit_kv.mflk").string();
    struct Cleaner {
        std::string p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } clean{ pool };

    mflash::GandalfConfig cfg;
    cfg.min_attention_score = 0.0;
    cfg.drop_transient_gdn  = false;

    mflash::MFlashKVStore store(64, cfg);
    std::string err;
    constexpr uint64_t kPoolBytes = 256ULL * mflash::kPageSize;
    check(store.init(pool, kPoolBytes, err), "KVStore init 1 MiB (256 blocks)");

    uint8_t page[mflash::kPageSize];
    for (uint64_t bid = 1; bid <= 320; ++bid) {
        for (size_t i = 0; i < mflash::kPageSize; ++i) {
            page[i] = static_cast<uint8_t>((bid * 17 + i) & 0xFF);
        }
        mflash::KvBlockMeta meta{ bid, false, 0.9, 5 };
        bool admitted = false;
        check(store.stage_kv_block(meta, page, admitted, err) && admitted, "stage block into KVStore");
    }
    check(store.flush_pending(err), "flush remaining blocks");
    check(store.wrap_evictions() == 64, "ring wrap-around evicted exactly 64 overwritten blocks");
    check(store.ssd_blocks_stored() == 256, "stored block map capped at 256 physical slots");

    uint8_t out[mflash::kPageSize];
    bool crc_ok = false;
    check(!store.read_block_verified(1, out, crc_ok, err), "evicted block 1 is cleanly invalidated");

    check(store.read_block_verified(320, out, crc_ok, err) && crc_ok, "surviving block 320 passes CRC32");
    bool exact_match = true;
    for (size_t i = 0; i < mflash::kPageSize; ++i) {
        if (out[i] != static_cast<uint8_t>((320 * 17 + i) & 0xFF)) {
            exact_match = false;
            break;
        }
    }
    check(exact_match, "surviving block 320 bytes match bit-for-bit");

    uint32_t hits1 = 0, reads1 = 0, hits2 = 0, reads2 = 0;
    std::vector<uint64_t> batch = { 300, 301, 302, 303 };
    check(store.fetch_kv_blocks(batch, hits1, reads1, err) && reads1 == 4, "first fetch reads 4 blocks from SSD");
    check(store.fetch_kv_blocks(batch, hits2, reads2, err) && hits2 == 4 && reads2 == 0, "second fetch hits 100% in ClassLRU");
}

static void test_two_layer_lookahead_and_prefetch() {
    mflash::EngramPrefetcher engram(10000);
    std::vector<uint64_t> p1, p2;
    engram.compute_offsets(10, 20, 30, p1);
    engram.compute_offsets(10, 20, 30, p2);
    check(p1.size() == 16 && p1 == p2, "EngramPrefetcher deterministic 16 pages");
    bool bounds_ok = true;
    for (uint64_t idx : p1) if (idx >= 10000) bounds_ok = false;
    check(bounds_ok, "EngramPrefetcher offsets within table bounds");

    alignas(32) float h[2048];
    for (int i = 0; i < 2048; ++i) h[i] = 0.02f * std::sin(static_cast<float>(i));

    mflash::SpecPrefetchAdapter spec(888);
    std::vector<uint32_t> exps;
    spec.predict_top_m(h, 8, exps);
    std::unordered_set<uint32_t> uniq(exps.begin(), exps.end());
    check(exps.size() == 8 && uniq.size() == 8, "SpecPrefetchAdapter returns 8 unique experts");

    mflash::TwoLayerLookaheadScheduler sched(40, 2, 512, 32);
    mflash::LookaheadPlan plan = sched.predict_for_layer(5, h, 48);
    check(plan.source_layer == 5 && plan.target_layer == 7 && plan.lookahead_depth == 2, "Lookahead d=2 targets layer L+2");
    check(plan.predicted_blocks.size() == 48, "Lookahead oversample returns 48 candidates");

    mflash::GDNLookaheadProjector proj(777);
    alignas(32) float q_exact[512];
    proj.forward(h, q_exact);
    mflash::CorrectiveResult exact_res = sched.reconcile_exact(7, q_exact, plan.predicted_blocks);
    check(exact_res.recall == 1.0 && exact_res.corrective_reads == 0, "exact query gives 100% recall and 0 corrective reads");

    std::mt19937 rng(99);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    for (int i = 0; i < 512; ++i) q_exact[i] += noise(rng);
    mflash::CorrectiveResult noisy_res = sched.reconcile_exact(7, q_exact, plan.predicted_blocks);
    check(noisy_res.exact_hits + noisy_res.corrective_reads == 32, "hits + corrective reads always recover exact top-K");
    check(noisy_res.missing_blocks.size() == noisy_res.corrective_reads, "missing_blocks matches corrective_reads count");
}

static void test_synthetic_gguf_v3_parser() {
    std::string path = (fs::temp_directory_path() / "mflash_unit_synth.gguf").string();
    struct Cleaner {
        std::string p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } clean{ path };

    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        auto write_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto write_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto write_str = [&](const std::string& s) {
            write_u64(s.size());
            f.write(s.data(), static_cast<std::streamsize>(s.size()));
        };

        f.write("GGUF", 4);
        write_u32(3);
        write_u64(2);
        write_u64(1);

        write_str("general.alignment");
        write_u32(4);
        write_u32(64);

        write_str("blk.0.ffn_gate_exps.weight");
        write_u32(2);
        write_u64(1024);
        write_u64(64);
        write_u32(0);
        write_u64(0);

        write_str("per_layer_token_embd.weight");
        write_u32(2);
        write_u64(512);
        write_u64(32);
        write_u32(1);
        write_u64(1024ULL * 64ULL * 4ULL);

        uint64_t hdr_end = static_cast<uint64_t>(f.tellp());
        uint64_t rem = hdr_end % 64;
        uint64_t pad_align = (rem == 0) ? 0 : (64 - rem);
        uint64_t payload_bytes = pad_align + (1024ULL * 64ULL * 4ULL) + (512ULL * 32ULL * 2ULL);
        std::vector<char> pad(static_cast<size_t>(payload_bytes), 0);
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    mflash::GgufSummary sum;
    std::string err;
    check(mflash::parse_gguf_header(path, sum, err), "parse_gguf_header parses synthetic v3 file");
    check(sum.version == 3 && sum.alignment == 64 && sum.metadata_kv_count == 1, "GGUF header metadata values match");
    check(sum.tensors.size() == 2, "GGUF tensor count matches");
    if (sum.tensors.size() == 2) {
        check(sum.tensors[0].name == "blk.0.ffn_gate_exps.weight", "tensor 0 name matches");
        check(sum.tensors[0].est_bytes == 1024ULL * 64ULL * 4ULL, "tensor 0 F32 byte size exact");
        check(sum.tensors[1].name == "per_layer_token_embd.weight", "tensor 1 name matches");
        check(sum.tensors[1].est_bytes == 512ULL * 32ULL * 2ULL, "tensor 1 F16 byte size exact");
    }

    mflash::GgufBreakdown brk = mflash::classify_gguf_tensors(sum);
    check(brk.total_tensors == 2 && brk.moe_expert_tensors == 1 && brk.engram_tensors == 1 && brk.trunk_tensors == 0,
          "classify_gguf_tensors counts MoE and Engram accurately");
    check(brk.moe_total_bytes == 1024ULL * 64ULL * 4ULL && brk.engram_total_bytes == 512ULL * 32ULL * 2ULL,
          "classify_gguf_tensors byte sums exact");
}

static void test_cuda_pipe_sanity() {
    mflash::MFlashCudaPipe pipe;
    std::string err;
    if (!pipe.init(err)) {
        std::cout << "[SKIP] CUDA driver indisponivel neste host (" << err << ")\n";
        return;
    }
    auto info = pipe.device_info();
    check(info.total_vram_bytes > 0 && info.cc_major >= 5, "CUDA device info valid");
    uint64_t pinned_mb = pipe.probe_wddm_pinned_limit_mb(512, 256);
    check(pinned_mb >= 256, "CUDA WDDM pinned allocation probe >= 256 MiB");
}

int main() {
    std::cout << "=== MFlashKV-Local Automated Test Suite ===\n";
    test_crc32();
    test_tinylfu_and_class_lru();
    test_gandalf_tbw_guard();
    test_ioring_validation_and_external_arena();
    test_kv_store_crc_and_wraparound();
    test_two_layer_lookahead_and_prefetch();
    test_synthetic_gguf_v3_parser();
    test_cuda_pipe_sanity();

    std::cout << "Passed: " << g_passed << " | Failed: " << g_failed << "\n";
    return (g_failed == 0) ? 0 : 1;
}
