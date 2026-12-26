#include "mflash_io.hpp"

#include <windows.h>
#include <ioringapi.h>
#include <winioctl.h>

#include <chrono>
#include <cstring>
#include <sstream>

namespace mflash {

struct MFlashIO::Impl {
    HANDLE         file_handle = INVALID_HANDLE_VALUE;
    HIORING        io_ring     = nullptr;
    void*          arena       = nullptr;
    size_t         arena_bytes = 0;
    bool           owns_arena  = false;
    uint32_t       slots       = 0;
    uint32_t       slot_bytes  = 0;
    IoCapabilities caps;
};

static std::string hr_to_string(HRESULT hr, const char* context) {
    std::ostringstream oss;
    oss << context << " falhou (HRESULT=0x" << std::hex << static_cast<uint32_t>(hr) << ")";
    return oss.str();
}

static std::string winerr_to_string(DWORD err, const char* context) {
    std::ostringstream oss;
    oss << context << " falhou (Win32Error=" << err << ")";
    return oss.str();
}

MFlashIO::MFlashIO() : impl_(new Impl()) {}

MFlashIO::~MFlashIO() {
    close();
    delete impl_;
}

void MFlashIO::close() {
    if (!impl_) return;
    if (impl_->io_ring) {
        CloseIoRing(impl_->io_ring);
        impl_->io_ring = nullptr;
    }
    if (impl_->file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(impl_->file_handle);
        impl_->file_handle = INVALID_HANDLE_VALUE;
    }
    if (impl_->arena) {
        if (impl_->owns_arena) {
            VirtualFree(impl_->arena, 0, MEM_RELEASE);
        }
        impl_->arena = nullptr;
        impl_->arena_bytes = 0;
        impl_->owns_arena = false;
    }
    impl_->slots = 0;
    impl_->slot_bytes = 0;
    impl_->caps = IoCapabilities{};
}

bool MFlashIO::preallocate_contiguous(const std::string& path,
                                      uint64_t size_bytes,
                                      std::string& err_out) {
    if (size_bytes == 0 || (size_bytes % kPageSize) != 0) {
        err_out = "size_bytes deve ser multiplo nao-nulo de 4096";
        return false;
    }

    HANDLE h = CreateFileA(path.c_str(),
                           GENERIC_WRITE,
                           0,
                           nullptr,
                           CREATE_ALWAYS,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_out = winerr_to_string(GetLastError(), "CreateFileA(preallocate)");
        return false;
    }

    FILE_END_OF_FILE_INFO eof_info{};
    eof_info.EndOfFile.QuadPart = static_cast<LONGLONG>(size_bytes);
    if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &eof_info, sizeof(eof_info))) {
        err_out = winerr_to_string(GetLastError(), "SetFileInformationByHandle(EOF)");
        CloseHandle(h);
        return false;
    }

    constexpr uint32_t kChunk = 1024 * 1024;
    void* buf = VirtualAlloc(nullptr, kChunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) {
        err_out = "VirtualAlloc(1 MiB) falhou";
        CloseHandle(h);
        return false;
    }
    std::memset(buf, 0xA5, kChunk);

    uint64_t written_total = 0;
    while (written_total < size_bytes) {
        uint32_t to_write = static_cast<uint32_t>(
            (size_bytes - written_total) < kChunk ? (size_bytes - written_total) : kChunk);
        DWORD written = 0;
        if (!WriteFile(h, buf, to_write, &written, nullptr) || written != to_write) {
            err_out = winerr_to_string(GetLastError(), "WriteFile(preallocate)");
            VirtualFree(buf, 0, MEM_RELEASE);
            CloseHandle(h);
            return false;
        }
        written_total += written;
    }

    VirtualFree(buf, 0, MEM_RELEASE);
    CloseHandle(h);
    return true;
}

bool MFlashIO::write_coalesced_test(const std::string& path,
                                    uint64_t total_bytes,
                                    uint32_t chunk_bytes,
                                    double& out_mb_per_sec,
                                    std::string& err_out) {
    if (chunk_bytes == 0 || (chunk_bytes % kPageSize) != 0 || (total_bytes % chunk_bytes) != 0) {
        err_out = "chunk_bytes e total_bytes devem ser alinhados a 4096";
        return false;
    }

    HANDLE h = CreateFileA(path.c_str(),
                           GENERIC_WRITE,
                           0,
                           nullptr,
                           CREATE_ALWAYS,
                           FILE_FLAG_NO_BUFFERING,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_out = winerr_to_string(GetLastError(), "CreateFileA(write_test)");
        return false;
    }

    void* buf = VirtualAlloc(nullptr, chunk_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) {
        err_out = "VirtualAlloc falhou";
        CloseHandle(h);
        return false;
    }
    std::memset(buf, 0x5A, chunk_bytes);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t written_total = 0;
    while (written_total < total_bytes) {
        DWORD w = 0;
        if (!WriteFile(h, buf, chunk_bytes, &w, nullptr) || w != chunk_bytes) {
            err_out = winerr_to_string(GetLastError(), "WriteFile(write_test)");
            VirtualFree(buf, 0, MEM_RELEASE);
            CloseHandle(h);
            return false;
        }
        written_total += w;
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    out_mb_per_sec = (secs > 0.0) ? ((static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / secs) : 0.0;

    VirtualFree(buf, 0, MEM_RELEASE);
    CloseHandle(h);
    return true;
}

bool MFlashIO::open_read_only(const std::string& path,
                              uint32_t max_queue_depth,
                              uint32_t slot_size_bytes,
                              std::string& err_out) {
    return open_read_only_impl(path, nullptr, max_queue_depth, slot_size_bytes, err_out);
}

bool MFlashIO::open_read_only_external(const std::string& path,
                                       void* external_arena,
                                       uint32_t max_queue_depth,
                                       uint32_t slot_size_bytes,
                                       std::string& err_out) {
    if (!external_arena || (reinterpret_cast<uintptr_t>(external_arena) % kPageSize) != 0) {
        err_out = "external_arena deve ser nao-nulo e alinhado a 4096 bytes";
        return false;
    }
    return open_read_only_impl(path, external_arena, max_queue_depth, slot_size_bytes, err_out);
}

bool MFlashIO::open_read_only_impl(const std::string& path,
                                   void* external_arena,
                                   uint32_t max_queue_depth,
                                   uint32_t slot_size_bytes,
                                   std::string& err_out) {
    close();

    if (max_queue_depth == 0 || slot_size_bytes == 0 || (slot_size_bytes % kPageSize) != 0) {
        err_out = "max_queue_depth > 0 e slot_size_bytes multiplo de 4096 sao obrigatorios";
        return false;
    }

    IORING_CAPABILITIES caps{};
    HRESULT hr = QueryIoRingCapabilities(&caps);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "QueryIoRingCapabilities");
        return false;
    }

    impl_->caps.max_version     = static_cast<uint32_t>(caps.MaxVersion);
    impl_->caps.max_sq_size     = caps.MaxSubmissionQueueSize;
    impl_->caps.max_cq_size     = caps.MaxCompletionQueueSize;
    impl_->caps.backend_name    = "Windows11-IoRing";
    impl_->caps.external_buffer = (external_arena != nullptr);

    HANDLE h = CreateFileA(path.c_str(),
                           GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr,
                           OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_out = winerr_to_string(GetLastError(), "CreateFileA(read)");
        return false;
    }
    impl_->file_handle = h;

    FS_BPIO_INPUT bpio_in{};
    bpio_in.Operation = FS_BPIO_OP_ENABLE;
    FS_BPIO_OUTPUT bpio_out{};
    DWORD bytes_ret = 0;
    BOOL bpio_ok = DeviceIoControl(h,
                                   FSCTL_MANAGE_BYPASS_IO,
                                   &bpio_in, sizeof(bpio_in),
                                   &bpio_out, sizeof(bpio_out),
                                   &bytes_ret, nullptr);
    impl_->caps.bypass_io_active = (bpio_ok != FALSE);

    uint32_t sq = max_queue_depth < 64 ? 64 : max_queue_depth * 2;
    IORING_CREATE_FLAGS cflags{};
    hr = CreateIoRing(caps.MaxVersion, cflags, sq, sq, &impl_->io_ring);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "CreateIoRing");
        close();
        return false;
    }

    impl_->slots       = max_queue_depth;
    impl_->slot_bytes  = slot_size_bytes;
    impl_->arena_bytes = static_cast<size_t>(max_queue_depth) * slot_size_bytes;
    if (external_arena) {
        impl_->arena      = external_arena;
        impl_->owns_arena = false;
    } else {
        impl_->arena      = VirtualAlloc(nullptr, impl_->arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        impl_->owns_arena = true;
    }
    if (!impl_->arena) {
        err_out = "VirtualAlloc(ring arena) falhou";
        close();
        return false;
    }

    HANDLE handles[1] = { impl_->file_handle };
    hr = BuildIoRingRegisterFileHandles(impl_->io_ring, 1, handles, 1);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "BuildIoRingRegisterFileHandles");
        close();
        return false;
    }

    std::vector<IORING_BUFFER_INFO> reg_bufs(max_queue_depth);
    auto* base = static_cast<uint8_t*>(impl_->arena);
    for (uint32_t i = 0; i < max_queue_depth; ++i) {
        reg_bufs[i].Address = base + static_cast<size_t>(i) * slot_size_bytes;
        reg_bufs[i].Length  = slot_size_bytes;
    }
    hr = BuildIoRingRegisterBuffers(impl_->io_ring, max_queue_depth, reg_bufs.data(), 2);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "BuildIoRingRegisterBuffers");
        close();
        return false;
    }

    UINT32 submitted = 0;
    hr = SubmitIoRing(impl_->io_ring, 2, 5000, &submitted);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "SubmitIoRing(register)");
        close();
        return false;
    }

    IORING_CQE cqe{};
    for (int i = 0; i < 2; ++i) {
        hr = PopIoRingCompletion(impl_->io_ring, &cqe);
        if (FAILED(hr) || FAILED(cqe.ResultCode)) {
            err_out = hr_to_string(FAILED(hr) ? hr : cqe.ResultCode, "PopIoRingCompletion(register)");
            close();
            return false;
        }
    }

    return true;
}

bool MFlashIO::submit_read_batch_sync(const std::vector<IoRequest>& reqs, std::string& err_out) {
    if (reqs.empty()) return true;
    if (!impl_->io_ring) {
        err_out = "MFlashIO nao inicializado";
        return false;
    }

    IORING_HANDLE_REF file_ref = IoRingHandleRefFromIndex(0);
    for (const auto& r : reqs) {
        if ((r.file_offset % kPageSize) != 0 || r.length == 0 || (r.length % kPageSize) != 0) {
            err_out = "IoRequest fora de alinhamento 4096 bytes";
            return false;
        }
        if (r.buf_index >= impl_->slots || (r.buf_offset + r.length) > impl_->slot_bytes) {
            err_out = "IoRequest excede limites do buffer registrado";
            return false;
        }
        IORING_BUFFER_REF buf_ref = IoRingBufferRefFromIndexAndOffset(r.buf_index, r.buf_offset);
        HRESULT hr = BuildIoRingReadFile(impl_->io_ring,
                                         file_ref,
                                         buf_ref,
                                         r.length,
                                         r.file_offset,
                                         static_cast<UINT_PTR>(r.user_data),
                                         IOSQE_FLAGS_NONE);
        if (FAILED(hr)) {
            err_out = hr_to_string(hr, "BuildIoRingReadFile");
            return false;
        }
    }

    UINT32 submitted = 0;
    const uint32_t n = static_cast<uint32_t>(reqs.size());
    HRESULT hr = SubmitIoRing(impl_->io_ring, n, 10000, &submitted);
    if (FAILED(hr)) {
        err_out = hr_to_string(hr, "SubmitIoRing(read)");
        return false;
    }

    uint32_t completed = 0;
    IORING_CQE cqe{};
    while (completed < n) {
        hr = PopIoRingCompletion(impl_->io_ring, &cqe);
        if (hr == S_OK) {
            if (FAILED(cqe.ResultCode)) {
                err_out = hr_to_string(cqe.ResultCode, "CQE(read)");
                return false;
            }
            ++completed;
        } else if (hr == S_FALSE) {
            hr = SubmitIoRing(impl_->io_ring, n - completed, 10000, &submitted);
            if (FAILED(hr)) {
                err_out = hr_to_string(hr, "SubmitIoRing(wait)");
                return false;
            }
        } else {
            err_out = hr_to_string(hr, "PopIoRingCompletion(read)");
            return false;
        }
    }
    return true;
}

void* MFlashIO::buffer_ptr(uint32_t slot_index) const {
    if (!impl_->arena || slot_index >= impl_->slots) return nullptr;
    return static_cast<uint8_t*>(impl_->arena) + static_cast<size_t>(slot_index) * impl_->slot_bytes;
}

uint32_t MFlashIO::slot_count() const { return impl_->slots; }
uint32_t MFlashIO::slot_size() const { return impl_->slot_bytes; }
IoCapabilities MFlashIO::capabilities() const { return impl_->caps; }

}
