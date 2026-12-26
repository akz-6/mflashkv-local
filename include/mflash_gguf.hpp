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

bool parse_gguf_header(const std::string& path, GgufSummary& out, std::string& err_out);

}
