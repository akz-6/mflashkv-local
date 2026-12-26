#include "mflash_gguf.hpp"

#include <algorithm>
#include <fstream>

namespace mflash {

namespace {

template <typename T>
bool read_pod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

bool read_str(std::ifstream& f, std::string& s) {
    uint64_t len = 0;
    if (!read_pod(f, len)) return false;
    if (len > (1ULL << 26)) return false;
    s.resize(static_cast<size_t>(len));
    if (len > 0 && !f.read(s.data(), static_cast<std::streamsize>(len))) return false;
    return true;
}

bool skip_gguf_value(std::ifstream& f, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7:
            f.seekg(1, std::ios::cur); return static_cast<bool>(f);
        case 2: case 3:
            f.seekg(2, std::ios::cur); return static_cast<bool>(f);
        case 4: case 5: case 6:
            f.seekg(4, std::ios::cur); return static_cast<bool>(f);
        case 10: case 11: case 12:
            f.seekg(8, std::ios::cur); return static_cast<bool>(f);
        case 8: {
            uint64_t len = 0;
            if (!read_pod(f, len)) return false;
            f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            return static_cast<bool>(f);
        }
        case 9: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(f, elem_type) || !read_pod(f, count)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(f, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

}

bool parse_gguf_header(const std::string& path, GgufSummary& out, std::string& err_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err_out = "Nao foi possivel abrir o arquivo GGUF: " + path;
        return false;
    }

    f.seekg(0, std::ios::end);
    out.file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    char magic[4]{};
    if (!f.read(magic, 4) || std::string(magic, 4) != "GGUF") {
        err_out = "Magic GGUF invalido";
        return false;
    }

    uint64_t tensor_count = 0;
    if (!read_pod(f, out.version) || !read_pod(f, tensor_count) || !read_pod(f, out.metadata_kv_count)) {
        err_out = "Falha ao ler cabecalho GGUF";
        return false;
    }

    out.alignment = 32;
    for (uint64_t i = 0; i < out.metadata_kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_str(f, key) || !read_pod(f, vtype)) {
            err_out = "Falha ao ler chave de metadado GGUF";
            return false;
        }
        if (key == "general.alignment" && vtype == 4) {
            uint32_t al = 32;
            if (!read_pod(f, al)) return false;
            out.alignment = al;
        } else {
            if (!skip_gguf_value(f, vtype)) {
                err_out = "Falha ao pular valor de metadado: " + key;
                return false;
            }
        }
    }

    out.tensors.clear();
    out.tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo ti;
        uint32_t n_dims = 0;
        if (!read_str(f, ti.name) || !read_pod(f, n_dims)) {
            err_out = "Falha ao ler tensor #" + std::to_string(i);
            return false;
        }
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!read_pod(f, ti.dims[d])) return false;
        }
        if (!read_pod(f, ti.ggml_type) || !read_pod(f, ti.rel_offset)) {
            err_out = "Falha ao ler tipo/offset do tensor: " + ti.name;
            return false;
        }
        out.tensors.push_back(std::move(ti));
    }

    uint64_t pos = static_cast<uint64_t>(f.tellg());
    uint64_t rem = pos % out.alignment;
    out.data_section_offset = (rem == 0) ? pos : (pos + (out.alignment - rem));

    std::vector<size_t> order(out.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return out.tensors[a].rel_offset < out.tensors[b].rel_offset;
    });

    for (size_t k = 0; k < order.size(); ++k) {
        auto& cur = out.tensors[order[k]];
        cur.abs_offset = out.data_section_offset + cur.rel_offset;
        uint64_t next_abs = (k + 1 < order.size())
            ? (out.data_section_offset + out.tensors[order[k + 1]].rel_offset)
            : out.file_size;
        cur.est_bytes = (next_abs > cur.abs_offset) ? (next_abs - cur.abs_offset) : 0;
    }

    return true;
}

}
