#include "mflash_io.hpp"
#include "mflash_prefetch.hpp"

#include <intrin.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string default_e2e_path() {
    return (fs::temp_directory_path() / "mflash_e2e_512m.mflk").string();
}

static void busy_compute_us(double target_us) {
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < target_us) {
        _mm_pause();
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Uso: mflash_e2e_sim [caminho_pool_temp] [tokens]\n";
        return 0;
    }

    std::string err;
    std::string ssd_file = (argc > 1) ? argv[1] : default_e2e_path();
    int kTokens          = (argc > 2) ? std::stoi(argv[2]) : 20;
    if (kTokens < 4) kTokens = 4;

    constexpr uint64_t kFileBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxPages  = kFileBytes / mflash::kPageSize;

    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{ ssd_file };

    std::cout << "=== MFlashKV-Local End-to-End 4-Pillar Benchmark (Lookahead d=2 + Hybrid d=3 + Corrective Reads) ===\n";

    mflash::EngramPrefetcher engram(kMaxPages);
    mflash::GDNLookaheadProjector gdn_la(777);
    mflash::SpecPrefetchAdapter spec_la(888);

    constexpr uint32_t kNumLayers    = 40;
    constexpr uint32_t kBlocks       = 10;
    constexpr uint32_t kKvBlocksPool = 2048;
    constexpr uint32_t kQsaTopK      = 77;
    constexpr uint32_t kOversampleK  = 96;
    constexpr double kLayerComputeUs = 650.0;

    mflash::TwoLayerLookaheadScheduler sched_d2(kNumLayers, 2, kKvBlocksPool, kQsaTopK);
    mflash::TwoLayerLookaheadScheduler sched_d3(kNumLayers, 3, kKvBlocksPool, kQsaTopK);

    alignas(32) float h_vec[2048];
    alignas(32) float q_pred[512];
    alignas(32) float q_exact[512];
    for (int i = 0; i < 2048; ++i) h_vec[i] = 0.01f * static_cast<float>((i % 17) - 8);

    std::vector<uint64_t> engram_pages;
    std::vector<uint32_t> top_experts;

    auto tp0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) gdn_la.forward(h_vec, q_pred);
    auto tp1 = std::chrono::steady_clock::now();
    double gdn_la_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count() / 200.0;

    auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) spec_la.predict_top_m(h_vec, 8, top_experts);
    auto ts1 = std::chrono::steady_clock::now();
    double spec_la_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / 200.0;

    std::cout << std::fixed << std::setprecision(1)
              << "[Pilar 3 - AVX2 CPU] GDN_LA (2048->256->512)    : " << gdn_la_us << " us/camada\n"
              << "[Pilar 3 - AVX2 CPU] SpecPrefetch (2048->128->256): " << spec_la_us << " us/camada\n";

    if (!mflash::MFlashIO::preallocate_contiguous(ssd_file, kFileBytes, err)) {
        std::cerr << "Prealloc falhou: " << err << "\n";
        return 1;
    }

    mflash::MFlashIO io;
    if (!io.open_read_only(ssd_file, 128, mflash::kPageSize, err)) {
        std::cerr << "MFlashIO falhou: " << err << "\n";
        return 1;
    }
    std::cout << "[Pilar 1 - MFlashIO] Backend: " << io.capabilities().backend_name
              << " | BypassIO=" << (io.capabilities().bypass_io_active ? "ATIVO" : "FALLBACK") << "\n\n";

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint64_t> page_dist(0, kMaxPages - 1);

    gdn_la.forward(h_vec, q_pred);
    double q_norm_sq = 0.0;
    for (int j = 0; j < 512; ++j) q_norm_sq += static_cast<double>(q_pred[j]) * q_pred[j];
    const float q_rms = static_cast<float>(std::sqrt(q_norm_sq / 512.0));
    std::normal_distribution<float> drift_d2(0.0f, q_rms * 0.28f);
    std::normal_distribution<float> drift_d3(0.0f, q_rms * 0.34f);

    auto cosine_512 = [](const float* a, const float* b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int j = 0; j < 512; ++j) {
            dot += static_cast<double>(a[j]) * b[j];
            na  += static_cast<double>(a[j]) * a[j];
            nb  += static_cast<double>(b[j]) * b[j];
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    auto make_reqs_from_blocks = [&](const std::vector<uint64_t>& blocks, uint64_t salt) {
        std::vector<mflash::IoRequest> r(blocks.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            uint64_t page_idx = (blocks[i] * 53ULL + salt) % kMaxPages;
            r[i] = { page_idx * mflash::kPageSize, mflash::kPageSize, static_cast<uint32_t>(i), 0, blocks[i] };
        }
        return r;
    };

    auto ta0 = std::chrono::steady_clock::now();
    std::vector<mflash::IoRequest> reqs;
    for (int tok = 0; tok < kTokens; ++tok) {
        engram.compute_offsets(tok, tok + 1, tok + 2, engram_pages);
        reqs.resize(16);
        for (uint32_t i = 0; i < 16; ++i) {
            reqs[i] = { engram_pages[i] * mflash::kPageSize, mflash::kPageSize, i, 0, i };
        }
        io.submit_read_batch_sync(reqs, err);

        for (uint32_t blk = 0; blk < kBlocks; ++blk) {
            for (int g = 0; g < 3; ++g) busy_compute_us(kLayerComputeUs);
            reqs.resize(kQsaTopK);
            for (uint32_t i = 0; i < kQsaTopK; ++i) {
                reqs[i] = { page_dist(rng) * mflash::kPageSize, mflash::kPageSize, i, 0, i };
            }
            io.submit_read_batch_sync(reqs, err);
            busy_compute_us(kLayerComputeUs);
        }
    }
    auto ta1 = std::chrono::steady_clock::now();
    double ms_tok_sync = std::chrono::duration<double, std::milli>(ta1 - ta0).count() / kTokens;

    std::mutex mtx;
    std::condition_variable cv_req, cv_done;
    std::vector<mflash::IoRequest> queued_reqs;
    bool has_job = false, job_done = false, stop_worker = false;

    std::thread io_thread([&]() {
        while (true) {
            std::vector<mflash::IoRequest> local_reqs;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_req.wait(lk, [&]() { return has_job || stop_worker; });
                if (stop_worker && !has_job) break;
                local_reqs.swap(queued_reqs);
                has_job = false;
            }
            std::string terr;
            io.submit_read_batch_sync(local_reqs, terr);
            {
                std::lock_guard<std::mutex> lk(mtx);
                job_done = true;
            }
            cv_done.notify_one();
        }
    });

    auto dispatch_async = [&](std::vector<mflash::IoRequest>&& r) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            queued_reqs = std::move(r);
            job_done = false;
            has_job = true;
        }
        cv_req.notify_one();
    };

    auto wait_async = [&]() -> double {
        auto tw0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return job_done; });
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    };

    double stall_d2_ms = 0.0;
    double recall_d2_sum = 0.0;
    double cos_d2_sum = 0.0;
    uint64_t corr_d2_total = 0;
    uint64_t qsa_steps = 0;

    auto tb0 = std::chrono::steady_clock::now();
    for (int tok = 0; tok < kTokens; ++tok) {
        engram.compute_offsets(tok, tok + 1, tok + 2, engram_pages);
        std::vector<mflash::IoRequest> eng_r(16);
        for (uint32_t i = 0; i < 16; ++i) {
            eng_r[i] = { engram_pages[i] * mflash::kPageSize, mflash::kPageSize, i, 0, i };
        }
        dispatch_async(std::move(eng_r));

        for (uint32_t blk = 0; blk < kBlocks; ++blk) {
            uint32_t qsa_layer = blk * 4 + 3;
            uint32_t pred_layer = qsa_layer - 2;

            busy_compute_us(kLayerComputeUs);
            if (blk == 0) {
                stall_d2_ms += wait_async();
            }

            mflash::LookaheadPlan plan = sched_d2.predict_for_layer(pred_layer, h_vec, kOversampleK);
            dispatch_async(make_reqs_from_blocks(plan.predicted_blocks, qsa_layer));
            busy_compute_us(kLayerComputeUs);
            busy_compute_us(kLayerComputeUs);

            stall_d2_ms += wait_async();

            for (int j = 0; j < 512; ++j) q_exact[j] = q_pred[j] + drift_d2(rng);
            cos_d2_sum += cosine_512(q_pred, q_exact);
            mflash::CorrectiveResult cres = sched_d2.reconcile_exact(qsa_layer, q_exact, plan.predicted_blocks);
            recall_d2_sum += cres.recall;
            corr_d2_total += cres.corrective_reads;
            ++qsa_steps;

            if (!cres.missing_blocks.empty()) {
                auto tc0 = std::chrono::steady_clock::now();
                auto corr_reqs = make_reqs_from_blocks(cres.missing_blocks, qsa_layer);
                io.submit_read_batch_sync(corr_reqs, err);
                stall_d2_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            }

            busy_compute_us(kLayerComputeUs);
        }
    }
    auto tb1 = std::chrono::steady_clock::now();
    double ms_tok_d2 = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / kTokens;

    double stall_d3_ms = 0.0;
    double recall_d3_sum = 0.0;
    double cos_d3_sum = 0.0;
    uint64_t corr_d3_total = 0;

    auto tc_all_0 = std::chrono::steady_clock::now();
    for (int tok = 0; tok < kTokens; ++tok) {
        engram.compute_offsets(tok, tok + 1, tok + 2, engram_pages);
        std::vector<mflash::IoRequest> eng_r(16);
        for (uint32_t i = 0; i < 16; ++i) {
            eng_r[i] = { engram_pages[i] * mflash::kPageSize, mflash::kPageSize, i, 0, i };
        }
        dispatch_async(std::move(eng_r));

        for (uint32_t blk = 0; blk < kBlocks; ++blk) {
            uint32_t qsa_layer = blk * 4 + 3;
            mflash::LookaheadPlan plan;
            if (blk == 0) {
                busy_compute_us(kLayerComputeUs);
                stall_d3_ms += wait_async();
                plan = sched_d2.predict_for_layer(1, h_vec, kOversampleK);
                dispatch_async(make_reqs_from_blocks(plan.predicted_blocks, qsa_layer));
                busy_compute_us(kLayerComputeUs);
                busy_compute_us(kLayerComputeUs);
            } else {
                plan = sched_d3.predict_for_layer(qsa_layer - 3, h_vec, kOversampleK);
                dispatch_async(make_reqs_from_blocks(plan.predicted_blocks, qsa_layer));
                for (int g = 0; g < 3; ++g) busy_compute_us(kLayerComputeUs);
            }

            stall_d3_ms += wait_async();

            for (int j = 0; j < 512; ++j) q_exact[j] = q_pred[j] + drift_d3(rng);
            cos_d3_sum += cosine_512(q_pred, q_exact);
            mflash::CorrectiveResult cres = sched_d3.reconcile_exact(qsa_layer, q_exact, plan.predicted_blocks);
            recall_d3_sum += cres.recall;
            corr_d3_total += cres.corrective_reads;

            if (!cres.missing_blocks.empty()) {
                auto tcr0 = std::chrono::steady_clock::now();
                auto corr_reqs = make_reqs_from_blocks(cres.missing_blocks, qsa_layer);
                io.submit_read_batch_sync(corr_reqs, err);
                stall_d3_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcr0).count();
            }

            busy_compute_us(kLayerComputeUs);
        }
    }
    auto tc_all_1 = std::chrono::steady_clock::now();
    double ms_tok_d3 = std::chrono::duration<double, std::milli>(tc_all_1 - tc_all_0).count() / kTokens;

    {
        std::lock_guard<std::mutex> lk(mtx);
        stop_worker = true;
    }
    cv_req.notify_one();
    io_thread.join();

    std::cout << std::setprecision(2)
              << "=== RESULTADO END-TO-END (40 Camadas: 10x [3 GDN + 1 QSA], 77 top-K 4K/QSA + Engram) ===\n"
              << "Modo A (Sincrono d=0, sem lookahead)    : " << ms_tok_sync << " ms/tok (" << (1000.0 / ms_tok_sync) << " tok/s)\n"
              << "Modo B (2-Layer Lookahead d=2 + Corr.)  : " << ms_tok_d2   << " ms/tok (" << (1000.0 / ms_tok_d2)   << " tok/s)"
              << " | Speedup=" << (ms_tok_sync / ms_tok_d2) << "x"
              << " | CosSim=" << (cos_d2_sum / qsa_steps)
              << " | Recall=" << ((recall_d2_sum / qsa_steps) * 100.0) << "%"
              << " | Corr.Reads=" << (static_cast<double>(corr_d2_total) / qsa_steps) << "/QSA"
              << " | Stall=" << (stall_d2_ms / kTokens) << " ms/tok\n"
              << "Modo C (Hybrid 3xGDN d=3 + Engram+Corr.): " << ms_tok_d3   << " ms/tok (" << (1000.0 / ms_tok_d3)   << " tok/s)"
              << " | Speedup=" << (ms_tok_sync / ms_tok_d3) << "x"
              << " | CosSim=" << (cos_d3_sum / qsa_steps)
              << " | Recall=" << ((recall_d3_sum / qsa_steps) * 100.0) << "%"
              << " | Corr.Reads=" << (static_cast<double>(corr_d3_total) / qsa_steps) << "/QSA"
              << " | Stall=" << (stall_d3_ms / kTokens) << " ms/tok\n";

    return 0;
}
