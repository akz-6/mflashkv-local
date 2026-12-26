#include "mflash_runtime.hpp"

#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::cout << "Uso: mflash_gguf_stream <caminho_do_modelo.gguf>\n";
        return (argc < 2) ? 1 : 0;
    }

    std::string gguf_path = argv[1];

    mflash::MFlashRuntime rt;
    mflash::RealStreamStats st{};
    std::string err;

    std::cout << "=== MFlashRuntime: Leitura Real de Tensores MoE/Engram direto do GGUF no SSD ===\n";
    std::cout << "Modelo GGUF: " << gguf_path << "\n";

    if (!rt.benchmark_real_gguf_moe_streaming(gguf_path, st, err)) {
        std::cerr << "Erro: " << err << "\n";
        return 1;
    }

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    uint32_t trunk_count = st.total_tensors - st.moe_expert_tensors - st.engram_tensors;
    std::cout << std::fixed << std::setprecision(2)
              << "Total de tensores no GGUF  : " << st.total_tensors << "\n"
              << "Tensores de Experts MoE    : " << st.moe_expert_tensors
              << " (" << (st.moe_total_bytes / kGiB) << " GiB)\n"
              << "Tensores Engram/PLE (SSD)  : " << st.engram_tensors
              << " (" << (st.engram_total_bytes / kGiB) << " GiB)\n"
              << "Tensores do Trunk (VRAM)   : " << trunk_count
              << " (" << (st.trunk_total_bytes / kGiB) << " GiB)\n"
              << "BypassIO no arquivo GGUF   : " << (st.bypass_io_active ? "ATIVO" : "FALLBACK_IORING") << "\n"
              << "Banda real lendo GGUF      : " << st.real_gguf_read_gbs << " GiB/s\n"
              << "Latencia media (1.76 MiB)  : " << st.avg_slice_ms << " ms/slice\n";
    return 0;
}
