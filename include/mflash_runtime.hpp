#pragma once

#include "mflash_cuda_pipe.hpp"
#include "mflash_gguf.hpp"
#include "mflash_io.hpp"
#include "mflash_kv.hpp"
#include "mflash_prefetch.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mflash {

struct RealStreamStats {
    uint32_t total_tensors       = 0;
    uint32_t moe_expert_tensors  = 0;
    uint32_t engram_tensors      = 0;
    uint64_t moe_total_bytes     = 0;
    uint64_t engram_total_bytes  = 0;
    uint64_t trunk_total_bytes   = 0;
    double   real_gguf_read_gbs  = 0.0;
    double   avg_slice_ms        = 0.0;
    bool     bypass_io_active    = false;
};

class MFlashRuntime {
public:
    MFlashRuntime();
    ~MFlashRuntime();

    bool benchmark_real_gguf_moe_streaming(const std::string& gguf_path,
                                           RealStreamStats& out_stats,
                                           std::string& err_out);

private:
    MFlashIO io_;
};

}
