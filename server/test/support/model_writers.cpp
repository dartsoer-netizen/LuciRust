// SPDX-License-Identifier: Apache-2.0

#include "model_writers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <utility>

namespace luce_test {
namespace {

uint32_t crc32_of(const std::string & data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char ch : data) {
        crc ^= ch;
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void put16(std::string & out, uint16_t v) {
    out.push_back((char) (v & 0xFF));
    out.push_back((char) (v >> 8));
}

void put32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((char) ((v >> (8 * i)) & 0xFF));
}

// Pickle (protocol 2) of torch._utils._rebuild_tensor_v2 for a contiguous
// 1-D FloatStorage tensor of n elements, as torch.save emits it.
std::string torch_tensor_pickle(int n) {
    std::string p;
    auto binunicode = [&](const std::string & s) {
        p.push_back('X');
        put32(p, (uint32_t) s.size());
        p += s;
    };
    auto binint = [&](int v) {
        if (v < 256) {
            p.push_back('K');
            p.push_back((char) v);
        } else {
            p.push_back('M');
            put16(p, (uint16_t) v);
        }
    };
    int memo = 0;
    auto binput = [&]() {
        p.push_back('q');
        p.push_back((char) memo++);
    };
    p += "\x80\x02";
    p += "ctorch._utils\n_rebuild_tensor_v2\n";
    binput();
    p += "((";
    binunicode("storage");
    binput();
    p += "ctorch\nFloatStorage\n";
    binput();
    binunicode("0");
    binput();
    binunicode("cpu");
    binput();
    binint(n);
    p.push_back('t');
    binput();
    p.push_back('Q');   // BINPERSID: the storage record above
    binint(0);          // storage_offset
    binint(n);
    p.push_back('\x85'); // size = (n,)
    binput();
    binint(1);
    p.push_back('\x85'); // stride = (1,)
    binput();
    p.push_back('\x89'); // requires_grad = False
    p += "ccollections\nOrderedDict\n";
    binput();
    p += ")R";           // backward hooks = OrderedDict()
    binput();
    p.push_back('t');
    binput();
    p.push_back('R');
    binput();
    p.push_back('.');
    return p;
}

} // namespace

// ── GGUF ────────────────────────────────────────────────────────────────────

GgufWriter::GgufWriter(size_t tensor_bytes)
    : ctx_(ggml_init(ggml_init_params{ tensor_bytes, nullptr, false })), gguf_(gguf_init_empty()) {}

void GgufWriter::add(const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
    ggml_tensor * t = (ne2 > 1) ? ggml_new_tensor_3d(ctx_.get(), type, ne0, ne1, ne2)
                    : (ne1 > 1) ? ggml_new_tensor_2d(ctx_.get(), type, ne0, ne1)
                                : ggml_new_tensor_1d(ctx_.get(), type, ne0);
    std::memset(t->data, 0, ggml_nbytes(t));
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(gguf_.get(), t);
}

bool GgufWriter::write(const std::string & path, std::string & error) const {
    if (!gguf_write_to_file(gguf_.get(), path.c_str(), /*only_meta=*/false)) {
        error = "failed to write " + path;
        return false;
    }
    return true;
}

// ── safetensors ─────────────────────────────────────────────────────────────

void SafetensorsWriter::add(const std::string & name, std::vector<int64_t> shape, const char * dtype) {
    entries_[name] = Entry{ dtype, std::move(shape) };
}

bool SafetensorsWriter::write(const std::string & path, std::string & error) const {
    nlohmann::ordered_json hdr = nlohmann::ordered_json::object();
    hdr["__metadata__"] = { { "format", "pt" } };
    size_t off = 0;
    std::vector<size_t> sizes;
    for (const auto & [name, e] : entries_) {
        size_t n = (e.dtype == "F32") ? 4 : 2;
        for (int64_t d : e.shape) n *= (size_t) d;
        hdr[name] = { { "dtype", e.dtype }, { "shape", e.shape }, { "data_offsets", { off, off + n } } };
        sizes.push_back(n);
        off += n;
    }
    std::string text = hdr.dump();
    while (text.size() % 8 != 0) text.push_back(' ');
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        error = "failed to open " + path;
        return false;
    }
    const uint64_t hdr_len = text.size();
    f.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
    f.write(text.data(), (std::streamsize) text.size());
    const std::vector<char> zeros((size_t) 1 << 20, 0);
    for (size_t n : sizes) {
        while (n > 0) {
            const size_t k = std::min(n, zeros.size());
            f.write(zeros.data(), (std::streamsize) k);
            n -= k;
        }
    }
    if (!f) {
        error = "failed to write " + path;
        return false;
    }
    return true;
}

// ── PyTorch ZIP (.pt) ───────────────────────────────────────────────────────

bool write_torch_f32_vector_pt(const std::string & path, int n, std::string & error) {
    const std::vector<std::pair<std::string, std::string>> files = {
        { "archive/data.pkl", torch_tensor_pickle(n) },
        { "archive/data/0", std::string((size_t) n * sizeof(float), '\0') },
        { "archive/version", "3\n" },
    };
    std::string zip;
    std::string cdir;
    for (const auto & [name, data] : files) {
        const uint32_t crc = crc32_of(data);
        const uint32_t lfh_off = (uint32_t) zip.size();
        put32(zip, 0x04034b50u);
        put16(zip, 20);            // version needed
        put16(zip, 0);             // flags
        put16(zip, 0);             // method: stored
        put16(zip, 0);             // time
        put16(zip, 0x21);          // date (1980-01-01)
        put32(zip, crc);
        put32(zip, (uint32_t) data.size());
        put32(zip, (uint32_t) data.size());
        put16(zip, (uint16_t) name.size());
        put16(zip, 0);             // extra length
        zip += name;
        zip += data;

        put32(cdir, 0x02014b50u);
        put16(cdir, 20);           // version made by
        put16(cdir, 20);           // version needed
        put16(cdir, 0);
        put16(cdir, 0);
        put16(cdir, 0);
        put16(cdir, 0x21);
        put32(cdir, crc);
        put32(cdir, (uint32_t) data.size());
        put32(cdir, (uint32_t) data.size());
        put16(cdir, (uint16_t) name.size());
        put16(cdir, 0);            // extra
        put16(cdir, 0);            // comment
        put16(cdir, 0);            // disk
        put16(cdir, 0);            // internal attrs
        put32(cdir, 0);            // external attrs
        put32(cdir, lfh_off);
        cdir += name;
    }
    const uint32_t cd_off = (uint32_t) zip.size();
    zip += cdir;
    put32(zip, 0x06054b50u);
    put16(zip, 0);
    put16(zip, 0);
    put16(zip, (uint16_t) files.size());
    put16(zip, (uint16_t) files.size());
    put32(zip, (uint32_t) cdir.size());
    put32(zip, cd_off);
    put16(zip, 0);

    std::ofstream f(path, std::ios::binary);
    f.write(zip.data(), (std::streamsize) zip.size());
    if (!f) {
        error = "failed to write " + path;
        return false;
    }
    return true;
}

} // namespace luce_test
