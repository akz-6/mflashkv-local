#include "mflash_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string default_bench_path() {
    return (fs::temp_directory_path() / "mflash_io_bench.bin").string();
}

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Uso: mflash_bench [caminho_arquivo_temp] [tamanho_MiB]\n";
        return 0;
    }

    std::string test_file = (argc > 1) ? argv[1] : default_bench_path();
    uint64_t size_mb      = (argc > 2) ? std::stoull(argv[2]) : 512;
    if (size_mb < 16) size_mb = 16;
    uint64_t total_bytes  = size_mb * 1024ULL * 1024ULL;

    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{ test_file };

    std::string err;
    std::cout << "=== MFlashIO C++20 Native Benchmark (Windows 11 IoRing) ===\n";
    std::cout << "Arquivo alvo: " << test_file << " (" << size_mb << " MiB)\n";

    double write_mbs = 0.0;
    if (!mflash::MFlashIO::write_coalesced_test(test_file, total_bytes, 256 * 1024, write_mbs, err)) {
        std::cerr << "Erro escrita: " << err << "\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(1)
              << "FLUSH_256K_UNBUF : " << write_mbs << " MB/s (" << (write_mbs / 1024.0) << " GB/s)\n";

    {
        mflash::MFlashIO io;
        if (!io.open_read_only(test_file, 128, mflash::kPageSize, err)) {
            std::cerr << "Erro open_read_only(4K): " << err << "\n";
            return 1;
        }
        auto caps = io.capabilities();
        std::cout << "Backend          : " << caps.backend_name
                  << " | MaxVersion=" << caps.max_version
                  << " | MaxSQ=" << caps.max_sq_size
                  << " | BypassIO=" << (caps.bypass_io_active ? "ATIVO" : "FALLBACK_IORING") << "\n\n";

        const uint64_t max_blocks = total_bytes / mflash::kPageSize;
        std::mt19937_64 rng(1337);
        std::uniform_int_distribution<uint64_t> dist(0, max_blocks - 1);

        const std::vector<uint32_t> qds = {1, 16, 32, 64, 77};
        for (uint32_t qd : qds) {
            const int batches = (qd == 1) ? 4000 : 1500;
            std::vector<double> lats_us(batches);
            std::vector<mflash::IoRequest> reqs(qd);

            auto t_all_0 = std::chrono::steady_clock::now();
            for (int b = 0; b < batches; ++b) {
                for (uint32_t i = 0; i < qd; ++i) {
                    reqs[i].file_offset = dist(rng) * mflash::kPageSize;
                    reqs[i].length      = mflash::kPageSize;
                    reqs[i].buf_index   = i;
                    reqs[i].buf_offset  = 0;
                    reqs[i].user_data   = i + 1;
                }
                auto tb0 = std::chrono::steady_clock::now();
                if (!io.submit_read_batch_sync(reqs, err)) {
                    std::cerr << "Erro batch QD" << qd << ": " << err << "\n";
                    return 1;
                }
                auto tb1 = std::chrono::steady_clock::now();
                lats_us[b] = std::chrono::duration<double, std::micro>(tb1 - tb0).count();
            }
            auto t_all_1 = std::chrono::steady_clock::now();
            double total_s = std::chrono::duration<double>(t_all_1 - t_all_0).count();

            std::sort(lats_us.begin(), lats_us.end());
            double p50 = lats_us[static_cast<size_t>(batches * 0.50)];
            double p99 = lats_us[static_cast<size_t>(batches * 0.99)];
            double iops = (static_cast<double>(batches) * qd) / total_s;
            double mbs  = (iops * 4096.0) / (1024.0 * 1024.0);

            std::printf("IORING_CPP_4K_QD%-2u: %7.0f IOPS (%6.1f MB/s) | P50=%6.1f us | P99=%6.1f us | Amort=%5.2f us/blk\n",
                        qd, iops, mbs, p50, p99, p50 / qd);
        }
    }

    {
        constexpr uint32_t kExpertPackBytes = 440 * 4096;
        mflash::MFlashIO io;
        if (!io.open_read_only(test_file, 4, kExpertPackBytes, err)) {
            std::cerr << "Erro open_read_only(expert): " << err << "\n";
            return 1;
        }
        const uint64_t num_packs = total_bytes / kExpertPackBytes;
        std::vector<mflash::IoRequest> reqs(1);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t p = 0; p < num_packs; ++p) {
            reqs[0] = { p * kExpertPackBytes, kExpertPackBytes, 0, 0, p + 1 };
            if (!io.submit_read_batch_sync(reqs, err)) {
                std::cerr << "Erro expert read: " << err << "\n";
                return 1;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        double mbs  = (static_cast<double>(num_packs) * kExpertPackBytes / (1024.0 * 1024.0)) / secs;
        double ms_per_pack = (secs * 1000.0) / num_packs;
        std::printf("\nEXPERT_PACK_1.76MiB: %6.1f MB/s (%.2f GB/s) | %.2f ms/expert\n",
                    mbs, mbs / 1024.0, ms_per_pack);
    }

    return 0;
}
