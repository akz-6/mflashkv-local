#include "mflash_gguf.hpp"
#include "mflash_io.hpp"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

static void print_breakdown(const mflash::GgufBreakdown& b) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(2)
              << "Total de Tensores : " << b.total_tensors << "\n"
              << "MoE Experts       : " << b.moe_expert_tensors << " (" << (b.moe_total_bytes / kGiB) << " GiB)\n"
              << "Tabela Engram/PLE : " << b.engram_tensors << " (" << (b.engram_total_bytes / kGiB) << " GiB)\n"
              << "Trunk (VRAM)      : " << b.trunk_tensors << " (" << (b.trunk_total_bytes / kGiB) << " GiB)\n";
}

static int cmd_inspect(const std::string& path) {
    mflash::GgufSummary sum;
    std::string err;
    if (!mflash::parse_gguf_header(path, sum, err)) {
        std::cerr << "Erro ao inspecionar GGUF: " << err << "\n";
        return 1;
    }

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(2)
              << "=== GGUF INSPECT ===\n"
              << "Arquivo           : " << path << "\n"
              << "Tamanho           : " << (sum.file_size / kGiB) << " GiB\n"
              << "Versao GGUF       : v" << sum.version << "\n"
              << "Metadados KV      : " << sum.metadata_kv_count << "\n";
    print_breakdown(mflash::classify_gguf_tensors(sum));
    return 0;
}

static int cmd_stream(const std::string& path) {
    mflash::GgufStreamStats st{};
    std::string err;
    std::cout << "=== GGUF STREAMING (Windows 11 IoRing + BypassIO) ===\n";
    std::cout << "Modelo GGUF       : " << path << "\n";

    if (!mflash::benchmark_gguf_moe_streaming(path, st, err)) {
        std::cerr << "Erro no streaming GGUF: " << err << "\n";
        return 1;
    }

    print_breakdown(st.breakdown);
    std::cout << std::fixed << std::setprecision(2)
              << "BypassIO          : " << (st.bypass_io_active ? "ATIVO" : "FALLBACK_IORING") << "\n"
              << "Banda real GGUF   : " << st.real_gguf_read_gbs << " GiB/s\n"
              << "Latencia (1.76MiB): " << st.avg_slice_ms << " ms/slice\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Uso:\n"
                  << "  mflash_pack inspect <arquivo.gguf>\n"
                  << "  mflash_pack stream <arquivo.gguf>\n"
                  << "  mflash_pack prealloc <kv_pool.mflk> <tamanho_MiB>\n";
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "inspect") {
        return cmd_inspect(argv[2]);
    }
    if (cmd == "stream") {
        return cmd_stream(argv[2]);
    }
    if (cmd == "prealloc" && argc >= 4) {
        uint64_t mb = std::stoull(argv[3]);
        std::string err;
        std::cout << "Pre-alocando container contiguo 4K-aligned: " << argv[2] << " (" << mb << " MiB)...\n";
        if (!mflash::MFlashIO::preallocate_contiguous(argv[2], mb * 1024ULL * 1024ULL, err)) {
            std::cerr << "Erro: " << err << "\n";
            return 1;
        }
        std::cout << "Container criado com sucesso!\n";
        return 0;
    }

    std::cerr << "Comando desconhecido: " << cmd << "\n";
    return 1;
}
