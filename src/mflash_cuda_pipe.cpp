#include "mflash_cuda_pipe.hpp"
#include "mflash_io.hpp"

#include <intrin.h>
#include <windows.h>

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace mflash {

using CUresult    = int;
using CUdevice    = int;
using CUcontext   = void*;
using CUstream    = void*;
using CUevent     = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE = 0x01;
constexpr unsigned int CU_STREAM_NON_BLOCKING   = 0x01;
constexpr unsigned int CU_EVENT_DISABLE_TIMING  = 0x02;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

using pfn_cuInit               = CUresult(WINAPI*)(unsigned int);
using pfn_cuDeviceGet          = CUresult(WINAPI*)(CUdevice*, int);
using pfn_cuDeviceGetName      = CUresult(WINAPI*)(char*, int, CUdevice);
using pfn_cuDeviceGetAttr      = CUresult(WINAPI*)(int*, int, CUdevice);
using pfn_cuCtxCreate_v2       = CUresult(WINAPI*)(CUcontext*, unsigned int, CUdevice);
using pfn_cuCtxDestroy_v2      = CUresult(WINAPI*)(CUcontext);
using pfn_cuMemGetInfo_v2      = CUresult(WINAPI*)(size_t*, size_t*);
using pfn_cuMemAlloc_v2        = CUresult(WINAPI*)(CUdeviceptr*, size_t);
using pfn_cuMemFree_v2         = CUresult(WINAPI*)(CUdeviceptr);
using pfn_cuMemHostAlloc       = CUresult(WINAPI*)(void**, size_t, unsigned int);
using pfn_cuMemFreeHost        = CUresult(WINAPI*)(void*);
using pfn_cuStreamCreate       = CUresult(WINAPI*)(CUstream*, unsigned int);
using pfn_cuStreamDestroy_v2   = CUresult(WINAPI*)(CUstream);
using pfn_cuStreamSynchronize  = CUresult(WINAPI*)(CUstream);
using pfn_cuStreamWaitEvent    = CUresult(WINAPI*)(CUstream, CUevent, unsigned int);
using pfn_cuMemcpyHtoDAsync_v2 = CUresult(WINAPI*)(CUdeviceptr, const void*, size_t, CUstream);
using pfn_cuEventCreate        = CUresult(WINAPI*)(CUevent*, unsigned int);
using pfn_cuEventDestroy_v2    = CUresult(WINAPI*)(CUevent);
using pfn_cuEventRecord        = CUresult(WINAPI*)(CUevent, CUstream);
using pfn_cuEventSynchronize   = CUresult(WINAPI*)(CUevent);

struct MFlashCudaPipe::Impl {
    HMODULE   dll = nullptr;
    CUdevice  dev = 0;
    CUcontext ctx = nullptr;
    CudaDeviceInfo info;

    pfn_cuInit               cuInit              = nullptr;
    pfn_cuDeviceGet          cuDeviceGet         = nullptr;
    pfn_cuDeviceGetName      cuDeviceGetName     = nullptr;
    pfn_cuDeviceGetAttr      cuDeviceGetAttr     = nullptr;
    pfn_cuCtxCreate_v2       cuCtxCreate         = nullptr;
    pfn_cuCtxDestroy_v2      cuCtxDestroy        = nullptr;
    pfn_cuMemGetInfo_v2      cuMemGetInfo        = nullptr;
    pfn_cuMemAlloc_v2        cuMemAlloc          = nullptr;
    pfn_cuMemFree_v2         cuMemFree           = nullptr;
    pfn_cuMemHostAlloc       cuMemHostAlloc      = nullptr;
    pfn_cuMemFreeHost        cuMemFreeHost       = nullptr;
    pfn_cuStreamCreate       cuStreamCreate      = nullptr;
    pfn_cuStreamDestroy_v2   cuStreamDestroy     = nullptr;
    pfn_cuStreamSynchronize  cuStreamSynchronize = nullptr;
    pfn_cuStreamWaitEvent    cuStreamWaitEvent   = nullptr;
    pfn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync   = nullptr;
    pfn_cuEventCreate        cuEventCreate       = nullptr;
    pfn_cuEventDestroy_v2    cuEventDestroy      = nullptr;
    pfn_cuEventRecord        cuEventRecord       = nullptr;
    pfn_cuEventSynchronize   cuEventSynchronize  = nullptr;
};

template <typename T>
static bool load_sym(HMODULE dll, const char* name, T& fn, std::string& err) {
    fn = reinterpret_cast<T>(GetProcAddress(dll, name));
    if (!fn) {
        err = std::string("Simbolo CUDA ausente em nvcuda.dll: ") + name;
        return false;
    }
    return true;
}

static void spin_wait_us(double us) {
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < us) {
        _mm_pause();
    }
}

MFlashCudaPipe::MFlashCudaPipe() : impl_(new Impl()) {}
MFlashCudaPipe::~MFlashCudaPipe() { shutdown(); delete impl_; }

void MFlashCudaPipe::shutdown() {
    if (!impl_) return;
    if (impl_->ctx && impl_->cuCtxDestroy) {
        impl_->cuCtxDestroy(impl_->ctx);
        impl_->ctx = nullptr;
    }
    if (impl_->dll) {
        FreeLibrary(impl_->dll);
        impl_->dll = nullptr;
    }
}

bool MFlashCudaPipe::init(std::string& err_out) {
    shutdown();
    impl_->dll = LoadLibraryA("nvcuda.dll");
    if (!impl_->dll) {
        err_out = "Nao foi possivel carregar nvcuda.dll (driver NVIDIA ausente)";
        return false;
    }

    if (!load_sym(impl_->dll, "cuInit", impl_->cuInit, err_out)) return false;
    if (!load_sym(impl_->dll, "cuDeviceGet", impl_->cuDeviceGet, err_out)) return false;
    if (!load_sym(impl_->dll, "cuDeviceGetName", impl_->cuDeviceGetName, err_out)) return false;
    if (!load_sym(impl_->dll, "cuDeviceGetAttribute", impl_->cuDeviceGetAttr, err_out)) return false;
    if (!load_sym(impl_->dll, "cuCtxCreate_v2", impl_->cuCtxCreate, err_out)) return false;
    if (!load_sym(impl_->dll, "cuCtxDestroy_v2", impl_->cuCtxDestroy, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemGetInfo_v2", impl_->cuMemGetInfo, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemAlloc_v2", impl_->cuMemAlloc, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemFree_v2", impl_->cuMemFree, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemHostAlloc", impl_->cuMemHostAlloc, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemFreeHost", impl_->cuMemFreeHost, err_out)) return false;
    if (!load_sym(impl_->dll, "cuStreamCreate", impl_->cuStreamCreate, err_out)) return false;
    if (!load_sym(impl_->dll, "cuStreamDestroy_v2", impl_->cuStreamDestroy, err_out)) return false;
    if (!load_sym(impl_->dll, "cuStreamSynchronize", impl_->cuStreamSynchronize, err_out)) return false;
    if (!load_sym(impl_->dll, "cuStreamWaitEvent", impl_->cuStreamWaitEvent, err_out)) return false;
    if (!load_sym(impl_->dll, "cuMemcpyHtoDAsync_v2", impl_->cuMemcpyHtoDAsync, err_out)) return false;
    if (!load_sym(impl_->dll, "cuEventCreate", impl_->cuEventCreate, err_out)) return false;
    if (!load_sym(impl_->dll, "cuEventDestroy_v2", impl_->cuEventDestroy, err_out)) return false;
    if (!load_sym(impl_->dll, "cuEventRecord", impl_->cuEventRecord, err_out)) return false;
    if (!load_sym(impl_->dll, "cuEventSynchronize", impl_->cuEventSynchronize, err_out)) return false;

    if (impl_->cuInit(0) != CUDA_SUCCESS) { err_out = "cuInit falhou"; return false; }
    if (impl_->cuDeviceGet(&impl_->dev, 0) != CUDA_SUCCESS) { err_out = "cuDeviceGet(0) falhou"; return false; }

    char name[128]{};
    impl_->cuDeviceGetName(name, sizeof(name), impl_->dev);
    impl_->info.name = name;
    impl_->cuDeviceGetAttr(&impl_->info.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, impl_->dev);
    impl_->cuDeviceGetAttr(&impl_->info.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, impl_->dev);

    if (impl_->cuCtxCreate(&impl_->ctx, 0, impl_->dev) != CUDA_SUCCESS) {
        err_out = "cuCtxCreate falhou";
        return false;
    }
    size_t free_b = 0, tot_b = 0;
    impl_->cuMemGetInfo(&free_b, &tot_b);
    impl_->info.free_vram_bytes  = free_b;
    impl_->info.total_vram_bytes = tot_b;
    return true;
}

CudaDeviceInfo MFlashCudaPipe::device_info() const { return impl_->info; }

uint64_t MFlashCudaPipe::probe_wddm_pinned_limit_mb(uint64_t max_probe_mb, uint64_t step_mb) {
    std::vector<void*> ptrs;
    uint64_t total_mb = 0;
    while (total_mb + step_mb <= max_probe_mb) {
        void* p = nullptr;
        CUresult r = impl_->cuMemHostAlloc(&p, static_cast<size_t>(step_mb) * 1024ULL * 1024ULL, CU_MEMHOSTALLOC_PORTABLE);
        if (r != CUDA_SUCCESS || !p) break;
        ptrs.push_back(p);
        total_mb += step_mb;
    }
    for (void* p : ptrs) impl_->cuMemFreeHost(p);
    return total_mb;
}

bool MFlashCudaPipe::run_3stage_benchmark(const std::string& ssd_file_path,
                                          uint64_t file_size_bytes,
                                          PipeBenchResult& out,
                                          std::string& err_out) {
    constexpr size_t kH2dBytes   = 64 * 1024 * 1024;
    constexpr size_t kStageBytes = 40 * 1024 * 1024;
    void* pinned_64m = nullptr;
    CUdeviceptr d_triple[3]{0, 0, 0};
    CUstream s_copy = nullptr, s_comp = nullptr;
    CUevent  ev_ready[3]{nullptr, nullptr, nullptr};

    auto cleanup = [&]() {
        for (int i = 0; i < 3; ++i) {
            if (ev_ready[i]) impl_->cuEventDestroy(ev_ready[i]);
            if (d_triple[i]) impl_->cuMemFree(d_triple[i]);
        }
        if (s_copy) impl_->cuStreamDestroy(s_copy);
        if (s_comp) impl_->cuStreamDestroy(s_comp);
        if (pinned_64m) impl_->cuMemFreeHost(pinned_64m);
    };

    if (impl_->cuMemHostAlloc(&pinned_64m, kH2dBytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
        err_out = "cuMemHostAlloc(64 MiB) falhou";
        return false;
    }
    std::memset(pinned_64m, 0x3C, kH2dBytes);

    for (int i = 0; i < 3; ++i) {
        if (impl_->cuMemAlloc(&d_triple[i], kStageBytes) != CUDA_SUCCESS) {
            cleanup();
            err_out = "cuMemAlloc(Triple Buffer VRAM) falhou";
            return false;
        }
        impl_->cuEventCreate(&ev_ready[i], CU_EVENT_DISABLE_TIMING);
    }
    impl_->cuStreamCreate(&s_copy, CU_STREAM_NON_BLOCKING);
    impl_->cuStreamCreate(&s_comp, CU_STREAM_NON_BLOCKING);

    constexpr int kH2dIters = 20;
    impl_->cuMemcpyHtoDAsync(d_triple[0], pinned_64m, kStageBytes, s_copy);
    impl_->cuStreamSynchronize(s_copy);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kH2dIters; ++i) {
        impl_->cuMemcpyHtoDAsync(d_triple[i % 3], pinned_64m, kStageBytes, s_copy);
    }
    impl_->cuStreamSynchronize(s_copy);
    auto t1 = std::chrono::steady_clock::now();
    double h2d_s = std::chrono::duration<double>(t1 - t0).count();
    out.h2d_pinned_gbs = (static_cast<double>(kStageBytes) * kH2dIters / (1024.0 * 1024.0 * 1024.0)) / h2d_s;

    {
        MFlashIO io;
        bool zero_copy = io.open_read_only_external(ssd_file_path, pinned_64m, 128, kPageSize, err_out);
        if (!zero_copy) {
            err_out.clear();
            if (!io.open_read_only(ssd_file_path, 128, kPageSize, err_out)) {
                cleanup();
                return false;
            }
        }
        out.zero_copy_ioring = zero_copy;
        out.bypass_io_active = io.capabilities().bypass_io_active;

        const uint64_t max_blocks = file_size_bytes / kPageSize;
        std::mt19937_64 rng(2026);
        std::uniform_int_distribution<uint64_t> dist(0, max_blocks - 1);

        constexpr uint32_t kBurst = 77;
        constexpr int kRounds = 200;
        std::vector<IoRequest> reqs(kBurst);

        auto tb0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kRounds; ++r) {
            for (uint32_t i = 0; i < kBurst; ++i) {
                reqs[i] = { dist(rng) * kPageSize, kPageSize, i, 0, i + 1 };
            }
            if (!io.submit_read_batch_sync(reqs, err_out)) {
                cleanup();
                return false;
            }

            int slot = r % 3;
            const size_t xfer = static_cast<size_t>(kBurst) * kPageSize;
            if (!zero_copy) {
                std::memcpy(pinned_64m, io.buffer_ptr(0), xfer);
            }
            impl_->cuMemcpyHtoDAsync(d_triple[slot], pinned_64m, xfer, s_copy);
            impl_->cuEventRecord(ev_ready[slot], s_copy);
            impl_->cuStreamWaitEvent(s_comp, ev_ready[slot], 0);
        }
        impl_->cuStreamSynchronize(s_comp);
        auto tb1 = std::chrono::steady_clock::now();
        out.ssd_to_vram_77x4k_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / kRounds;
    }

    {
        constexpr uint32_t kExpertBytes = 440 * kPageSize;
        constexpr uint32_t kSlots       = 3;
        MFlashIO io;
        bool zero_copy = io.open_read_only_external(ssd_file_path, pinned_64m, kSlots, kExpertBytes, err_out);
        if (!zero_copy) {
            err_out.clear();
            if (!io.open_read_only(ssd_file_path, kSlots, kExpertBytes, err_out)) {
                cleanup();
                return false;
            }
        }

        const uint64_t n_packs    = 120;
        const uint64_t max_packs  = file_size_bytes / kExpertBytes;
        constexpr double kLayerUs = 1300.0;
        std::vector<IoRequest> req(1);

        auto ts0 = std::chrono::steady_clock::now();
        for (uint64_t p = 0; p < n_packs; ++p) {
            uint32_t slot = static_cast<uint32_t>(p % kSlots);
            req[0] = { (p % max_packs) * kExpertBytes, kExpertBytes, slot, 0, p + 1 };
            if (!io.submit_read_batch_sync(req, err_out)) {
                cleanup();
                return false;
            }
            const void* host_src = static_cast<uint8_t*>(pinned_64m) + static_cast<size_t>(slot) * kExpertBytes;
            if (!zero_copy) {
                std::memcpy(const_cast<void*>(host_src), io.buffer_ptr(slot), kExpertBytes);
            }
            impl_->cuMemcpyHtoDAsync(d_triple[slot], host_src, kExpertBytes, s_copy);
            impl_->cuEventRecord(ev_ready[slot], s_copy);
            impl_->cuStreamWaitEvent(s_comp, ev_ready[slot], 0);
        }
        impl_->cuStreamSynchronize(s_comp);
        auto ts1 = std::chrono::steady_clock::now();
        out.ssd_to_vram_expert_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count() / n_packs;

        auto tsync0 = std::chrono::steady_clock::now();
        for (uint64_t p = 0; p < n_packs; ++p) {
            uint32_t slot = static_cast<uint32_t>(p % kSlots);
            req[0] = { (p % max_packs) * kExpertBytes, kExpertBytes, slot, 0, p + 1 };
            if (!io.submit_read_batch_sync(req, err_out)) {
                cleanup();
                return false;
            }
            const void* host_src = static_cast<uint8_t*>(pinned_64m) + static_cast<size_t>(slot) * kExpertBytes;
            if (!zero_copy) {
                std::memcpy(const_cast<void*>(host_src), io.buffer_ptr(slot), kExpertBytes);
            }
            impl_->cuMemcpyHtoDAsync(d_triple[slot], host_src, kExpertBytes, s_copy);
            impl_->cuEventRecord(ev_ready[slot], s_copy);
            impl_->cuStreamWaitEvent(s_comp, ev_ready[slot], 0);
            impl_->cuStreamSynchronize(s_comp);
            spin_wait_us(kLayerUs);
        }
        auto tsync1 = std::chrono::steady_clock::now();
        out.sync_stage_ms = std::chrono::duration<double, std::milli>(tsync1 - tsync0).count() / n_packs;

        std::mutex mtx;
        std::condition_variable cv_req, cv_done;
        bool has_job = false;
        bool job_done = false;
        bool stop_worker = false;
        uint64_t job_pack = 0;
        uint32_t job_slot = 0;
        bool worker_ok = true;
        std::string worker_err;

        std::thread io_worker([&]() {
            std::vector<IoRequest> wreq(1);
            while (true) {
                uint64_t pack_idx = 0;
                uint32_t slot_idx = 0;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_req.wait(lk, [&]() { return has_job || stop_worker; });
                    if (stop_worker && !has_job) break;
                    pack_idx = job_pack;
                    slot_idx = job_slot;
                    has_job = false;
                }
                wreq[0] = { (pack_idx % max_packs) * kExpertBytes, kExpertBytes, slot_idx, 0, pack_idx + 1 };
                std::string local_err;
                bool ok = io.submit_read_batch_sync(wreq, local_err);
                if (ok && !zero_copy) {
                    void* dst = static_cast<uint8_t*>(pinned_64m) + static_cast<size_t>(slot_idx) * kExpertBytes;
                    std::memcpy(dst, io.buffer_ptr(slot_idx), kExpertBytes);
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (!ok) {
                        worker_ok = false;
                        worker_err = local_err;
                    }
                    job_done = true;
                }
                cv_done.notify_one();
            }
        });

        auto dispatch_io = [&](uint64_t pack_idx, uint32_t slot_idx) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                job_pack = pack_idx;
                job_slot = slot_idx;
                job_done = false;
                has_job = true;
            }
            cv_req.notify_one();
        };

        auto wait_io = [&]() -> bool {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return job_done; });
            return worker_ok;
        };

        auto tov0 = std::chrono::steady_clock::now();
        dispatch_io(0, 0);
        for (uint64_t p = 0; p < n_packs; ++p) {
            uint32_t cur_slot = static_cast<uint32_t>(p % kSlots);
            if (!wait_io()) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stop_worker = true;
                }
                cv_req.notify_one();
                io_worker.join();
                err_out = worker_err;
                cleanup();
                return false;
            }
            const void* host_src = static_cast<uint8_t*>(pinned_64m) + static_cast<size_t>(cur_slot) * kExpertBytes;
            impl_->cuMemcpyHtoDAsync(d_triple[cur_slot], host_src, kExpertBytes, s_copy);
            impl_->cuEventRecord(ev_ready[cur_slot], s_copy);
            impl_->cuStreamWaitEvent(s_comp, ev_ready[cur_slot], 0);

            if (p + 1 < n_packs) {
                dispatch_io(p + 1, static_cast<uint32_t>((p + 1) % kSlots));
            }
            spin_wait_us(kLayerUs);
        }
        impl_->cuStreamSynchronize(s_comp);
        auto tov1 = std::chrono::steady_clock::now();

        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_worker = true;
        }
        cv_req.notify_one();
        io_worker.join();

        out.overlapped_stage_ms = std::chrono::duration<double, std::milli>(tov1 - tov0).count() / n_packs;
        out.overlap_speedup = (out.overlapped_stage_ms > 0.0)
            ? (out.sync_stage_ms / out.overlapped_stage_ms)
            : 1.0;
    }

    cleanup();
    return true;
}

}
