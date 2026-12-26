#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mflash {

struct GgufTensorInfo {
    std::string           name;
    std::vector<uint64_t> dims;
    uint32_t              ggml_type  = 0;
    uint64_t              rel_offset = 0;
    uint64_t              abs_offset = 0;
    uint64_t              est_bytes  = 0;
};

struct GgufSummary {
    uint32_t version             = 0;
    uint64_t file_size           = 0;
    uint64_t data_section_offset = 0;
    uint64_t metadata_kv_count   = 0;
    uint32_t alignment           = 32;
    std::vector<GgufTensorInfo> tensors;
};

struct GgufBreakdown {
    uint32_t total_tensors       = 0;
    uint32_t moe_expert_tensors  = 0;
    uint32_t engram_tensors      = 0;
    uint32_t trunk_tensors       = 0;
    uint64_t moe_total_bytes     = 0;
    uint64_t engram_total_bytes  = 0;
    uint64_t trunk_total_bytes   = 0;
};

struct GgufStreamStats {
    GgufBreakdown breakdown;
    double        real_gguf_read_gbs = 0.0;
    double        avg_slice_ms       = 0.0;
    bool          bypass_io_active   = false;
};

bool parse_gguf_header(const std::string& path, GgufSummary& out, std::string& err_out);
GgufBreakdown classify_gguf_tensors(const GgufSummary& summary);
bool benchmark_gguf_moe_streaming(const std::string& gguf_path,
                                  GgufStreamStats& out_stats,
                                  std::string& err_out);

}
