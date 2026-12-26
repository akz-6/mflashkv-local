#include "mflash_cuda_pipe.hpp"
#include "mflash_io.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static std::string default_pipe_path() {
    return (fs::temp_directory_path() / "mflash_pipe3_512m.bin").string();
}

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Uso: mflash_pipe_bench [caminho_arquivo_temp] [tamanho_MiB]\n";
        return 0;
    }

    mflash::MFlashCudaPipe pipe;
    std::string err;

    std::cout << "=== MFlashKV-Local Pilar 2: Pipeline Assincrono 3 Estagios (CUDA Driver + IoRing) ===\n";
    if (!pipe.init(err)) {
        std::cerr << "CUDA Init falhou: " << err << "\n";
        return 1;
    }

    auto info = pipe.device_info();
    std::cout << std::fixed << std::setprecision(2)
              << "GPU Detectada    : " << info.name << " (sm_" << info.cc_major << info.cc_minor << ")\n"
              << "VRAM Total/Livre : " << (info.total_vram_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB / "
              << (info.free_vram_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";

    uint64_t max_pin_mb = pipe.probe_wddm_pinned_limit_mb(14336, 512);
    std::cout << "Teto Pinned RAM  : " << max_pin_mb << " MiB (" << (max_pin_mb / 1024.0) << " GiB WDDM)\n";

    std::string tmp_file = (argc > 1) ? argv[1] : default_pipe_path();
    uint64_t size_mb     = (argc > 2) ? std::stoull(argv[2]) : 512;
    if (size_mb < 64) size_mb = 64;
    uint64_t bytes = size_mb * 1024ULL * 1024ULL;

    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{ tmp_file };

    if (!mflash::MFlashIO::preallocate_contiguous(tmp_file, bytes, err)) {
        std::cerr << "Prealloc falhou: " << err << "\n";
        return 1;
    }

    mflash::PipeBenchResult res{};
    res.max_pinned_ram_mb = max_pin_mb;
    if (!pipe.run_3stage_benchmark(tmp_file, bytes, res, err)) {
        std::cerr << "Pipeline benchmark falhou: " << err << "\n";
        return 1;
    }

    std::cout << "\n=== RESULTADOS MEDIDOS (NVMe -> Pinned RAM -> Copy Stream -> Triple Buffer VRAM) ===\n"
              << "IoRing Zero-Copy Pinned       : " << (res.zero_copy_ioring ? "ATIVO (0 memcpy CPU)" : "FALLBACK (staging)") << "\n"
              << "Windows 11 BypassIO           : " << (res.bypass_io_active ? "ATIVO" : "FALLBACK_IORING") << "\n"
              << "Banda PCIe H2D (Pinned->VRAM) : " << res.h2d_pinned_gbs << " GiB/s\n"
              << "Fim-a-fim 77x 4 KiB (QSA KV)  : " << res.ssd_to_vram_77x4k_ms << " ms\n"
              << "Fim-a-fim 1.76 MiB (Expert)   : " << res.ssd_to_vram_expert_ms << " ms\n"
              << "Estagio Sincrono (IO+H2D+GPU) : " << res.sync_stage_ms << " ms/camada\n"
              << "Estagio Overlapped 3-Stage    : " << res.overlapped_stage_ms << " ms/camada\n"
              << "Speedup real de Overlap       : " << res.overlap_speedup << "x\n";
    return 0;
}
