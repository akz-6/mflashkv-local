#include "mflash_prefetch.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

namespace mflash {

static inline float dot_avx2(const float* a, const float* b, uint32_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static void compress_512_to_64(const float* in_512, float* out_64) {
    for (uint32_t i = 0; i < 64; ++i) {
        float acc = 0.0f;
        const float* base = in_512 + static_cast<size_t>(i) * 8;
        for (uint32_t j = 0; j < 8; ++j) acc += base[j];
        out_64[i] = acc * 0.125f;
    }
}

EngramPrefetcher::EngramPrefetcher(uint64_t num_table_pages)
    : num_pages_(num_table_pages > 0 ? num_table_pages : 1) {}

void EngramPrefetcher::compute_offsets(uint32_t tok_t2, uint32_t tok_t1, uint32_t tok_t0,
                                       std::vector<uint64_t>& out_page_indices) const {
    out_page_indices.resize(16);
    uint64_t seed = (static_cast<uint64_t>(tok_t2) << 42) ^
                    (static_cast<uint64_t>(tok_t1) << 21) ^
                    static_cast<uint64_t>(tok_t0);
    for (uint32_t i = 0; i < 16; ++i) {
        uint64_t x = seed ^ (0x9E3779B97F4A7C15ULL * (i + 1));
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        out_page_indices[i] = x % num_pages_;
    }
}

GDNLookaheadProjector::GDNLookaheadProjector(uint32_t seed)
    : w1_(static_cast<size_t>(kRank) * kHiddenDim),
      w2_(static_cast<size_t>(kOutDim) * kRank) {
    std::mt19937 rng(seed);
    const float s1 = std::sqrt(2.0f / static_cast<float>(kHiddenDim));
    const float s2 = std::sqrt(2.0f / static_cast<float>(kRank));
    std::normal_distribution<float> d1(0.0f, s1);
    std::normal_distribution<float> d2(0.0f, s2);
    for (float& v : w1_) v = d1(rng);
    for (float& v : w2_) v = d2(rng);
}

void GDNLookaheadProjector::forward(const float* h_in, float* q_out) const {
    alignas(32) float mid[kRank];
    for (uint32_t r = 0; r < kRank; ++r) {
        float val = dot_avx2(w1_.data() + static_cast<size_t>(r) * kHiddenDim, h_in, kHiddenDim);
        mid[r] = silu(val);
    }
    for (uint32_t o = 0; o < kOutDim; ++o) {
        q_out[o] = dot_avx2(w2_.data() + static_cast<size_t>(o) * kRank, mid, kRank);
    }
}

SpecPrefetchAdapter::SpecPrefetchAdapter(uint32_t seed)
    : w1_(static_cast<size_t>(kRank) * kHiddenDim),
      w2_(static_cast<size_t>(kNumExperts) * kRank) {
    std::mt19937 rng(seed);
    const float s1 = std::sqrt(2.0f / static_cast<float>(kHiddenDim));
    const float s2 = std::sqrt(2.0f / static_cast<float>(kRank));
    std::normal_distribution<float> d1(0.0f, s1);
    std::normal_distribution<float> d2(0.0f, s2);
    for (float& v : w1_) v = d1(rng);
    for (float& v : w2_) v = d2(rng);
}

void SpecPrefetchAdapter::predict_top_m(const float* x_in, uint32_t top_m,
                                        std::vector<uint32_t>& out_experts) const {
    alignas(32) float mid[kRank];
    for (uint32_t r = 0; r < kRank; ++r) {
        float val = dot_avx2(w1_.data() + static_cast<size_t>(r) * kHiddenDim, x_in, kHiddenDim);
        mid[r] = silu(val);
    }

    float scores[kNumExperts];
    uint32_t idx[kNumExperts];
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        scores[e] = dot_avx2(w2_.data() + static_cast<size_t>(e) * kRank, mid, kRank);
        idx[e]    = e;
    }

    uint32_t m = std::min(top_m, kNumExperts);
    std::partial_sort(idx, idx + m, idx + kNumExperts,
                      [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    out_experts.assign(idx, idx + m);
}

TwoLayerLookaheadScheduler::TwoLayerLookaheadScheduler(uint32_t num_layers,
                                                       uint32_t lookahead_depth,
                                                       uint32_t num_kv_blocks,
                                                       uint32_t top_k)
    : num_layers_(num_layers),
      lookahead_depth_(lookahead_depth > 0 ? lookahead_depth : 2),
      num_kv_blocks_(num_kv_blocks),
      top_k_(std::min(top_k, num_kv_blocks)),
      projector_(777),
      layer_summaries_(num_layers) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (uint32_t l = 0; l < num_layers_; ++l) {
        layer_summaries_[l].resize(static_cast<size_t>(num_kv_blocks_) * kSummaryDim);
        for (float& v : layer_summaries_[l]) v = dist(rng);
    }
}

void TwoLayerLookaheadScheduler::index_block_summaries(uint32_t layer_id,
                                                       const std::vector<float>& flat_summaries) {
    if (layer_id >= num_layers_) return;
    if (flat_summaries.size() != static_cast<size_t>(num_kv_blocks_) * kSummaryDim) return;
    layer_summaries_[layer_id] = flat_summaries;
}

void TwoLayerLookaheadScheduler::score_top_k(uint32_t layer_id,
                                             const float* query_64,
                                             uint32_t k,
                                             std::vector<uint64_t>& out_ids) const {
    out_ids.clear();
    if (layer_id >= num_layers_ || num_kv_blocks_ == 0 || k == 0) return;

    const auto& table = layer_summaries_[layer_id];
    std::vector<std::pair<float, uint32_t>> scored(num_kv_blocks_);
    for (uint32_t b = 0; b < num_kv_blocks_; ++b) {
        scored[b] = { dot_avx2(table.data() + static_cast<size_t>(b) * kSummaryDim, query_64, kSummaryDim), b };
    }

    uint32_t take = std::min(k, num_kv_blocks_);
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    out_ids.reserve(take);
    for (uint32_t i = 0; i < take; ++i) {
        out_ids.push_back(scored[i].second);
    }
}

LookaheadPlan TwoLayerLookaheadScheduler::predict_for_layer(uint32_t current_layer,
                                                            const float* hidden_state_2048,
                                                            uint32_t oversample_k) const {
    LookaheadPlan plan;
    plan.source_layer    = current_layer;
    plan.lookahead_depth = lookahead_depth_;
    plan.target_layer    = current_layer + lookahead_depth_;
    if (plan.target_layer >= num_layers_) return plan;

    alignas(32) float q_hat_512[GDNLookaheadProjector::kOutDim];
    alignas(32) float q_hat_64[kSummaryDim];
    projector_.forward(hidden_state_2048, q_hat_512);
    compress_512_to_64(q_hat_512, q_hat_64);

    uint32_t k = (oversample_k > 0) ? std::min(oversample_k, num_kv_blocks_) : top_k_;
    score_top_k(plan.target_layer, q_hat_64, k, plan.predicted_blocks);
    return plan;
}

CorrectiveResult TwoLayerLookaheadScheduler::reconcile_exact(uint32_t layer_id,
                                                             const float* exact_query_512,
                                                             const std::vector<uint64_t>& prefetched_blocks) const {
    CorrectiveResult res;
    if (layer_id >= num_layers_) return res;

    alignas(32) float q_exact_64[kSummaryDim];
    compress_512_to_64(exact_query_512, q_exact_64);

    std::vector<uint64_t> exact_top_k;
    score_top_k(layer_id, q_exact_64, top_k_, exact_top_k);

    std::vector<uint64_t> sorted_pre(prefetched_blocks.begin(), prefetched_blocks.end());
    std::sort(sorted_pre.begin(), sorted_pre.end());
    for (uint64_t bid : exact_top_k) {
        if (std::binary_search(sorted_pre.begin(), sorted_pre.end(), bid)) {
            ++res.exact_hits;
        } else {
            res.missing_blocks.push_back(bid);
        }
    }
    res.corrective_reads = static_cast<uint32_t>(res.missing_blocks.size());
    res.recall = exact_top_k.empty()
        ? 1.0
        : (static_cast<double>(res.exact_hits) / static_cast<double>(exact_top_k.size()));
    return res;
}

}
