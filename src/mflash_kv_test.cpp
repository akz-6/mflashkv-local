#include "mflash_kv.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string default_pool_path() {
    return (fs::temp_directory_path() / "mflash_kv_test_256m.mflk").string();
}

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Uso: mflash_kv_test [caminho_pool.mflk] [tamanho_MiB]\n";
        return 0;
    }

    std::string pool_path = (argc > 1) ? argv[1] : default_pool_path();
    uint64_t pool_mb      = (argc > 2) ? std::stoull(argv[2]) : 256;
    if (pool_mb < 4) pool_mb = 4;
    uint64_t pool_bytes   = pool_mb * 1024ULL * 1024ULL;

    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{ pool_path };

    mflash::GandalfConfig gcfg;
    gcfg.tbw_limit_tb        = 100.0;
    gcfg.target_years        = 5.0;
    gcfg.min_attention_score = 0.20;
    gcfg.drop_transient_gdn  = true;

    mflash::MFlashKVStore store(1024, gcfg);
    std::string err;

    std::cout << "=== MFlashKVStore Benchmark (ClassLRU + TinyLFU + Gandalf TBW + CRC32 + Flush 256K) ===\n";
    std::cout << "Pool temporario    : " << pool_path << " (" << pool_mb << " MiB)\n";
    if (!store.init(pool_path, pool_bytes, err)) {
        std::cerr << "Init falhou: " << err << "\n";
        return 1;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> score_dist(0.0, 1.0);
    uint8_t page[mflash::kPageSize];

    std::vector<uint64_t> stored_qsa_ids;
    for (uint64_t i = 0; i < 4000; ++i) {
        mflash::KvBlockMeta meta;
        meta.block_id         = i + 1;
        meta.is_gdn_transient = (i % 4 != 3);
        meta.attention_score  = score_dist(rng);
        meta.expected_reuses  = (meta.attention_score > 0.3) ? 3 : 1;

        for (size_t b = 0; b < mflash::kPageSize; ++b) {
            page[b] = static_cast<uint8_t>((i * 31 + b) & 0xFF);
        }
        bool admitted = false;
        if (!store.stage_kv_block(meta, page, admitted, err)) {
            std::cerr << "Stage falhou: " << err << "\n";
            return 1;
        }
        if (admitted) stored_qsa_ids.push_back(meta.block_id);
    }
    if (!store.flush_pending(err)) {
        std::cerr << "Flush falhou: " << err << "\n";
        return 1;
    }

    uint32_t crc_checked = 0;
    uint32_t crc_passed  = 0;
    uint8_t readback[mflash::kPageSize];
    for (size_t i = 0; i < std::min<size_t>(32, stored_qsa_ids.size()); ++i) {
        bool ok_crc = false;
        if (!store.read_block_verified(stored_qsa_ids[i], readback, ok_crc, err)) {
            std::cerr << "read_block_verified falhou: " << err << "\n";
            return 1;
        }
        ++crc_checked;
        if (ok_crc) ++crc_passed;
    }

    double written_mib = store.admission().bytes_written() / (1024.0 * 1024.0);
    double daily_gb_est = (written_mib / 1024.0) * 500.0;

    std::cout << std::fixed << std::setprecision(2)
              << "Blocos produzidos  : 4000 (3000 GDN + 1000 QSA)\n"
              << "Admitidos no SSD   : " << store.admission().admitted_blocks()
              << " | Rejeitados (Gandalf): " << store.admission().rejected_blocks()
              << " (Reducao de escrita: " << (store.admission().write_reduction_ratio() * 100.0) << "%)\n"
              << "Bytes fisicos SSD  : " << written_mib << " MiB (vs 15.63 MiB ingenuo)\n"
              << "Orcamento TBW/dia  : " << (store.admission().daily_budget_bytes() / 1e9) << " GB/dia"
              << " | Vida util projetada (500 turnos/dia): " << store.admission().projected_lifespan_years(daily_gb_est) << " anos\n"
              << "Integridade CRC32  : " << crc_passed << "/" << crc_checked << " blocos bit-exatos\n"
              << "Wrap evictions     : " << store.wrap_evictions() << "\n";

    std::vector<uint64_t> hot_set(stored_qsa_ids.begin(),
                                  stored_qsa_ids.begin() + std::min<size_t>(300, stored_qsa_ids.size()));
    std::uniform_int_distribution<size_t> hot_dist(0, hot_set.size() - 1);
    std::uniform_int_distribution<size_t> all_dist(0, stored_qsa_ids.size() - 1);
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    uint64_t total_hits = 0, total_ssd = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 100; ++step) {
        std::vector<uint64_t> batch;
        batch.reserve(77);
        for (int k = 0; k < 77; ++k) {
            batch.push_back((coin(rng) < 0.85) ? hot_set[hot_dist(rng)] : stored_qsa_ids[all_dist(rng)]);
        }
        uint32_t h = 0, s = 0;
        if (!store.fetch_kv_blocks(batch, h, s, err)) {
            std::cerr << "Fetch falhou: " << err << "\n";
            return 1;
        }
        total_hits += h;
        total_ssd  += s;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms_per_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;

    std::cout << "100 passos (77 blk): Hits=" << total_hits
              << " | SSD Reads=" << total_ssd
              << " | Hit Rate=" << (store.cache().hit_rate() * 100.0) << "%"
              << " | Tempo medio/camada=" << ms_per_step << " ms\n";

    return (crc_passed == crc_checked) ? 0 : 1;
}
