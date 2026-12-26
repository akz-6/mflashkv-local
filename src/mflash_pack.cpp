#include "mflash_gguf.hpp"
#include "mflash_io.hpp"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

static int inspect_gguf(const std::string& path) {
    mflash::GgufSummary sum;
    std::string err;
    if (!mflash::parse_gguf_header(path, sum, err)) {
        std::cerr << "Erro ao inspecionar GGUF: " << err << "\n";
        return 1;
    }

    uint32_t moe_count = 0;
    uint32_t engram_count = 0;
    uint64_t moe_bytes = 0;
    uint64_t engram_bytes = 0;
    uint64_t trunk_bytes = 0;

    for (const auto& t : sum.tensors) {
        if (t.name.find("per_layer_token_embd") != std::string::npos ||
            t.name.find("engram") != std::string::npos) {
            ++engram_count;
            engram_bytes += t.est_bytes;
        } else if (t.name.find("_exps.") != std::string::npos ||
                   t.name.find(".experts.") != std::string::npos) {
            ++moe_count;
            moe_bytes += t.est_bytes;
        } else {
            trunk_bytes += t.est_bytes;
        }
    }

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(2)
              << "=== GGUF INSPECT ===\n"
              << "Arquivo           : " << path << "\n"
              << "Tamanho           : " << (sum.file_size / kGiB) << " GiB\n"
              << "Versao GGUF       : v" << sum.version << "\n"
              << "Metadados KV      : " << sum.metadata_kv_count << "\n"
              << "Total de Tensores : " << sum.tensors.size() << "\n"
              << "MoE Experts       : " << moe_count << " (" << (moe_bytes / kGiB) << " GiB)\n"
              << "Tabela Engram/PLE : " << engram_count << " (" << (engram_bytes / kGiB) << " GiB)\n"
              << "Trunk (VRAM)      : " << (sum.tensors.size() - moe_count - engram_count)
              << " (" << (trunk_bytes / kGiB) << " GiB)\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Uso:\n"
                  << "  mflash_pack inspect <arquivo.gguf>\n"
                  << "  mflash_pack prealloc <kv_pool.mflk> <tamanho_MiB>\n";
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "inspect") {
        return inspect_gguf(argv[2]);
    } else if (cmd == "prealloc" && argc >= 4) {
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
