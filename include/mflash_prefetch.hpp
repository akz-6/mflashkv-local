#pragma once

#include <cstdint>
#include <vector>

namespace mflash {

class EngramPrefetcher {
public:
    explicit EngramPrefetcher(uint64_t num_table_pages);
    void compute_offsets(uint32_t tok_t2, uint32_t tok_t1, uint32_t tok_t0,
                         std::vector<uint64_t>& out_page_indices) const;

private:
    uint64_t num_pages_;
};

class GDNLookaheadProjector {
public:
    static constexpr uint32_t kHiddenDim = 2048;
    static constexpr uint32_t kRank      = 256;
    static constexpr uint32_t kOutDim    = 512;

    explicit GDNLookaheadProjector(uint32_t seed = 777);

    void forward(const float* h_in, float* q_out) const;

private:
    std::vector<float> w1_;
    std::vector<float> w2_;
};

class SpecPrefetchAdapter {
public:
    static constexpr uint32_t kHiddenDim  = 2048;
    static constexpr uint32_t kRank       = 128;
    static constexpr uint32_t kNumExperts = 256;

    explicit SpecPrefetchAdapter(uint32_t seed = 888);

    void predict_top_m(const float* x_in, uint32_t top_m, std::vector<uint32_t>& out_experts) const;

private:
    std::vector<float> w1_;
    std::vector<float> w2_;
};

struct LookaheadPlan {
    uint32_t target_layer     = 0;
    uint32_t source_layer     = 0;
    uint32_t lookahead_depth  = 2;
    std::vector<uint64_t> predicted_blocks;
};

struct CorrectiveResult {
    uint32_t exact_hits       = 0;
    uint32_t corrective_reads = 0;
    double   recall           = 0.0;
    std::vector<uint64_t> missing_blocks;
};

class TwoLayerLookaheadScheduler {
public:
    static constexpr uint32_t kSummaryDim = 64;

    TwoLayerLookaheadScheduler(uint32_t num_layers,
                               uint32_t lookahead_depth,
                               uint32_t num_kv_blocks,
                               uint32_t top_k);

    void index_block_summaries(uint32_t layer_id, const std::vector<float>& flat_summaries);

    LookaheadPlan predict_for_layer(uint32_t current_layer,
                                    const float* hidden_state_2048,
                                    uint32_t oversample_k = 0) const;

    CorrectiveResult reconcile_exact(uint32_t layer_id,
                                     const float* exact_query_512,
                                     const std::vector<uint64_t>& prefetched_blocks) const;

    uint32_t lookahead_depth() const { return lookahead_depth_; }
    uint32_t top_k() const { return top_k_; }
    uint32_t num_kv_blocks() const { return num_kv_blocks_; }

private:
    void score_top_k(uint32_t layer_id,
                     const float* query_64,
                     uint32_t k,
                     std::vector<uint64_t>& out_ids) const;

    uint32_t num_layers_;
    uint32_t lookahead_depth_;
    uint32_t num_kv_blocks_;
    uint32_t top_k_;
    GDNLookaheadProjector projector_;
    std::vector<std::vector<float>> layer_summaries_;
};

}
