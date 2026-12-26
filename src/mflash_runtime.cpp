#include "mflash_runtime.hpp"

#include <chrono>
#include <vector>

namespace mflash {

MFlashRuntime::MFlashRuntime() = default;
MFlashRuntime::~MFlashRuntime() = default;

bool MFlashRuntime::benchmark_real_gguf_moe_streaming(const std::string& gguf_path,
                                                      RealStreamStats& out_stats,
                                                      std::string& err_out) {
    out_stats = RealStreamStats{};
    GgufSummary gguf;
    if (!parse_gguf_header(gguf_path, gguf, err_out)) {
        return false;
    }

    out_stats.total_tensors = static_cast<uint32_t>(gguf.tensors.size());
    std::vector<const GgufTensorInfo*> moe_tensors;

    for (const auto& t : gguf.tensors) {
        bool is_moe_exp = (t.name.find("ffn_gate_exps") != std::string::npos) ||
                          (t.name.find("ffn_up_exps")   != std::string::npos) ||
                          (t.name.find("ffn_down_exps") != std::string::npos);
        bool is_engram  = (t.name.find("per_layer_token_embd") != std::string::npos) ||
                          (t.name.find("engram")               != std::string::npos);
        if (is_moe_exp) {
            ++out_stats.moe_expert_tensors;
            out_stats.moe_total_bytes += t.est_bytes;
            moe_tensors.push_back(&t);
        } else if (is_engram) {
            ++out_stats.engram_tensors;
            out_stats.engram_total_bytes += t.est_bytes;
        } else {
            out_stats.trunk_total_bytes += t.est_bytes;
        }
    }

    if (moe_tensors.empty()) {
        err_out = "Nenhum tensor MoE (*_exps) encontrado no GGUF";
        return false;
    }

    constexpr uint32_t kSliceBytes = 440 * kPageSize;
    if (gguf.file_size < kSliceBytes) {
        err_out = "Arquivo GGUF menor que 1 slice de 1.76 MiB";
        return false;
    }

    if (!io_.open_read_only(gguf_path, 4, kSliceBytes, err_out)) {
        return false;
    }
    out_stats.bypass_io_active = io_.capabilities().bypass_io_active;

    constexpr uint32_t kReads = 160;
    std::vector<IoRequest> req(1);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kReads; ++i) {
        const auto* t = moe_tensors[i % moe_tensors.size()];
        uint64_t aligned_off = (t->abs_offset / kPageSize) * kPageSize;
        if (aligned_off + kSliceBytes > gguf.file_size) {
            aligned_off = ((gguf.file_size - kSliceBytes) / kPageSize) * kPageSize;
        }
        req[0] = { aligned_off, kSliceBytes, 0, 0, i + 1 };
        if (!io_.submit_read_batch_sync(req, err_out)) {
            io_.close();
            return false;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    out_stats.real_gguf_read_gbs = (static_cast<double>(kReads) * kSliceBytes / (1024.0 * 1024.0 * 1024.0)) / secs;
    out_stats.avg_slice_ms       = (secs * 1000.0) / kReads;
    io_.close();
    return true;
}

}
