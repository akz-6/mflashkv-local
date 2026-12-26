#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mflash {

struct CudaDeviceInfo {
    std::string name;
    int         cc_major         = 0;
    int         cc_minor         = 0;
    uint64_t    total_vram_bytes = 0;
    uint64_t    free_vram_bytes  = 0;
};

struct PipeBenchResult {
    double   h2d_pinned_gbs         = 0.0;
    double   ssd_to_vram_77x4k_ms   = 0.0;
    double   ssd_to_vram_expert_ms  = 0.0;
    double   sync_stage_ms          = 0.0;
    double   overlapped_stage_ms    = 0.0;
    double   overlap_speedup        = 0.0;
    uint64_t max_pinned_ram_mb      = 0;
    bool     zero_copy_ioring       = false;
    bool     bypass_io_active       = false;
};

class MFlashCudaPipe {
public:
    MFlashCudaPipe();
    ~MFlashCudaPipe();

    MFlashCudaPipe(const MFlashCudaPipe&) = delete;
    MFlashCudaPipe& operator=(const MFlashCudaPipe&) = delete;

    bool init(std::string& err_out);
    CudaDeviceInfo device_info() const;

    uint64_t probe_wddm_pinned_limit_mb(uint64_t max_probe_mb, uint64_t step_mb);

    bool run_3stage_benchmark(const std::string& ssd_file_path,
                              uint64_t file_size_bytes,
                              PipeBenchResult& out,
                              std::string& err_out);

    void shutdown();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}
