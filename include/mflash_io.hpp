#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mflash {

constexpr uint32_t kPageSize = 4096;

struct IoRequest {
    uint64_t file_offset = 0;
    uint32_t length      = kPageSize;
    uint32_t buf_index   = 0;
    uint32_t buf_offset  = 0;
    uint64_t user_data   = 0;
};

struct IoCapabilities {
    uint32_t max_version      = 0;
    uint32_t max_sq_size      = 0;
    uint32_t max_cq_size      = 0;
    bool     bypass_io_active = false;
    bool     external_buffer  = false;
    std::string backend_name;
};

class MFlashIO {
public:
    MFlashIO();
    ~MFlashIO();

    MFlashIO(const MFlashIO&) = delete;
    MFlashIO& operator=(const MFlashIO&) = delete;

    bool open_read_only(const std::string& path,
                        uint32_t max_queue_depth,
                        uint32_t slot_size_bytes,
                        std::string& err_out);

    bool open_read_only_external(const std::string& path,
                                 void* external_arena,
                                 uint32_t max_queue_depth,
                                 uint32_t slot_size_bytes,
                                 std::string& err_out);

    static bool preallocate_contiguous(const std::string& path,
                                       uint64_t size_bytes,
                                       std::string& err_out);

    static bool write_coalesced_test(const std::string& path,
                                     uint64_t total_bytes,
                                     uint32_t chunk_bytes,
                                     double& out_mb_per_sec,
                                     std::string& err_out);

    bool submit_read_batch_sync(const std::vector<IoRequest>& reqs, std::string& err_out);

    void* buffer_ptr(uint32_t slot_index) const;
    uint32_t slot_count() const;
    uint32_t slot_size() const;
    IoCapabilities capabilities() const;
    void close();

private:
    bool open_read_only_impl(const std::string& path,
                             void* external_arena,
                             uint32_t max_queue_depth,
                             uint32_t slot_size_bytes,
                             std::string& err_out);

    struct Impl;
    Impl* impl_ = nullptr;
};

}
