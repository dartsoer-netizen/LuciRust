// SPDX-License-Identifier: Apache-2.0

#include "inkling2_recording_backend.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace luce_test::inkling2_fp {
namespace {

// ── Buffer: plain host memory ───────────────────────────────────────────────
// calloc keeps untouched pages unmapped: graph buffers are allocated for every
// recorded graph but never written, because nothing is computed.

struct FreeDeleter {
    void operator()(void * p) const { std::free(p); }
};

struct HostBlock {
    std::unique_ptr<void, FreeDeleter> raw;            // calloc result
    void *                             base = nullptr; // raw rounded up to kAlignment (not owning)
};

constexpr size_t kAlignment = 64;

// ggml owns the buffer context as a void *; take it back into a unique_ptr.
void buffer_free(ggml_backend_buffer_t buffer) {
    std::unique_ptr<HostBlock> block(static_cast<HostBlock *>(buffer->context));
}

void * buffer_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<HostBlock *>(buffer->context)->base;
}

void buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset((char *) tensor->data + offset, value, size);
}

void buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy((char *) tensor->data + offset, data, size);
}

// Read-backs see zeros, whatever was uploaded: the graphs that depend on
// read-back data must take the same branch on every run.
void buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor *, void * data, size_t, size_t size) {
    std::memset(data, 0, size);
}

bool buffer_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    if (src->buffer && ggml_backend_buffer_is_host(src->buffer)) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer_get_base(buffer), value, buffer->size);
}

const ggml_backend_buffer_i kBufferIface = {
    /* .free_buffer   = */ buffer_free,
    /* .get_base      = */ buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ buffer_memset_tensor,
    /* .set_tensor    = */ buffer_set_tensor,
    /* .get_tensor    = */ buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ buffer_cpy_tensor,
    /* .clear         = */ buffer_clear,
    /* .reset         = */ nullptr,
};

const char * buft_get_name(ggml_backend_buffer_type_t) { return "RecordingHost"; }

ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto block = std::make_unique<HostBlock>();
    block->raw.reset(std::calloc(1, size + kAlignment));
    if (!block->raw) return nullptr;
    block->base = (void *) (((uintptr_t) block->raw.get() + kAlignment - 1) & ~(uintptr_t) (kAlignment - 1));
    return ggml_backend_buffer_init(buft, kBufferIface, block.release(), size);
}

size_t buft_get_alignment(ggml_backend_buffer_type_t) { return kAlignment; }

bool buft_is_host(ggml_backend_buffer_type_t) { return true; }

ggml_backend_buffer_type g_buft = {
    /* .iface = */ {
        /* .get_name       = */ buft_get_name,
        /* .alloc_buffer   = */ buft_alloc_buffer,
        /* .get_alignment  = */ buft_get_alignment,
        /* .get_max_size   = */ nullptr,
        /* .get_alloc_size = */ nullptr,
        /* .is_host        = */ buft_is_host,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

// ── Device ──────────────────────────────────────────────────────────────────

const char * dev_get_name(ggml_backend_dev_t) { return "Recording"; }
const char * dev_get_description(ggml_backend_dev_t) { return "graph fingerprint recorder"; }
void dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = 0; *total = 0; }
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }

void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type        = dev_get_type(dev);
    props->device_id   = nullptr;
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { /* .async = */ false, /* .host_buffer = */ false,
                    /* .buffer_from_host_ptr = */ false, /* .events = */ false };
}

ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t) { return &g_buft; }
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &g_buft; }

ggml_backend_device g_device = {
    /* .iface = */ {
        /* .get_name             = */ dev_get_name,
        /* .get_description      = */ dev_get_description,
        /* .get_memory           = */ dev_get_memory,
        /* .get_type             = */ dev_get_type,
        /* .get_props            = */ dev_get_props,
        /* .init_backend         = */ nullptr,
        /* .get_buffer_type      = */ dev_get_buffer_type,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ dev_supports_op,
        /* .supports_buft        = */ dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
    },
    /* .reg     = */ nullptr,
    /* .context = */ nullptr,
};

// ── Backend ─────────────────────────────────────────────────────────────────

struct Recorder {
    bool        recording = false;
    int         n_graphs  = 0;
    std::string text;
};

ggml_guid g_guid = { 0x6c, 0x75, 0x63, 0x69, 0x2d, 0x66, 0x70, 0x2d,
                     0x72, 0x65, 0x63, 0x6f, 0x72, 0x64, 0x65, 0x72 };

const char * backend_get_name(ggml_backend_t) { return "Recording"; }

// ggml owns the backend and its context as raw pointers; take both back into
// unique_ptrs (see recording_backend_new).
void backend_free(ggml_backend_t backend) {
    std::unique_ptr<ggml_backend> owned(backend);
    std::unique_ptr<Recorder> recorder(static_cast<Recorder *>(backend->context));
}

ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * rec = static_cast<Recorder *>(backend->context);
    if (rec->recording) {
        rec->text += serialize_graph(cgraph, rec->n_graphs);
        ++rec->n_graphs;
    }
    return GGML_STATUS_SUCCESS;
}

const ggml_backend_i kBackendIface = {
    /* .get_name            = */ backend_get_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

Recorder & recorder_of(ggml_backend_t backend) {
    GGML_ASSERT(recording_backend_is(backend));
    return *static_cast<Recorder *>(backend->context);
}

// ── Serialization ───────────────────────────────────────────────────────────

// Names are written as one token: bytes outside [A-Za-z0-9._-] become %XX.
std::string encode_name(const char * name) {
    if (!name || !*name) return "-";
    static const char * kHex = "0123456789ABCDEF";
    std::string out;
    for (const char * p = name; *p; ++p) {
        const unsigned char ch = (unsigned char) *p;
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '.' || ch == '_' || ch == '-') {
            out.push_back((char) ch);
        } else {
            out.push_back('%');
            out.push_back(kHex[ch >> 4]);
            out.push_back(kHex[ch & 15]);
        }
    }
    return out;
}

// op_params as 32-bit words in hex, '.'-separated, up to the last non-zero word.
std::string encode_op_params(const ggml_tensor * t) {
    constexpr int kWords = GGML_MAX_OP_PARAMS / (int) sizeof(int32_t);
    int last = -1;
    for (int i = 0; i < kWords; ++i) {
        if (t->op_params[i] != 0) last = i;
    }
    if (last < 0) return "-";
    std::string out;
    char buf[16];
    for (int i = 0; i <= last; ++i) {
        std::snprintf(buf, sizeof(buf), "%08" PRIx32, (uint32_t) t->op_params[i]);
        if (i) out.push_back('.');
        out += buf;
    }
    return out;
}

bool g_pointer_scan = false;
int  g_pointer_hits = 0;

struct MappedRange {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

std::vector<MappedRange> read_mapped_ranges() {
    std::vector<MappedRange> out;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) out.push_back({ lo, hi });
    }
    return out;
}

// Reports 8-byte windows of op_params (at every 4-byte offset) whose value
// lies inside a mapped region of this process.
void scan_op_params(const ggml_tensor * t, int graph_index, int node_index,
                    const std::vector<MappedRange> & ranges) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(t->op_params);
    for (size_t off = 0; off + sizeof(uint64_t) <= GGML_MAX_OP_PARAMS; off += sizeof(int32_t)) {
        uint64_t v = 0;
        std::memcpy(&v, bytes + off, sizeof(v));
        if (v < 0x10000) continue;
        for (const auto & r : ranges) {
            if (v >= r.lo && v < r.hi) {
                ++g_pointer_hits;
                std::fprintf(stderr, "[fingerprint] op_params pointer candidate: graph %d node %d op %s byte %zu value 0x%" PRIx64 "\n",
                             graph_index, node_index, ggml_op_desc(t), off, v);
                break;
            }
        }
    }
}

std::string join4(const int64_t v[4]) {
    std::ostringstream os;
    os << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[3];
    return os.str();
}

std::string join4(const size_t v[4]) {
    std::ostringstream os;
    os << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[3];
    return os.str();
}

constexpr const char * kDerivedSuffixes[] = {
    " (view)", " (reshaped)", " (permuted)", " (transposed)", " (cont)", " (copy)",
};

bool is_ggml_index_name(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() <= n || s.compare(0, n, prefix) != 0) return false;
    for (size_t i = n; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

// The real name of `t`, or of the tensor it views, following view chains; "" if none.
std::string real_name(const ggml_tensor * t) {
    for (; t; t = t->view_src) {
        if (!is_auto_tensor_name(t->name)) return t->name;
    }
    return "";
}

// Name written for leaf `t`: its own if real, else derived from its first consumer.
std::string leaf_name(const ggml_cgraph * graph, const ggml_tensor * t) {
    if (!is_auto_tensor_name(t->name)) return t->name;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        std::string slot;
        if (n->view_src == t) slot = "vs";
        for (int s = 0; slot.empty() && s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == t) slot = std::to_string(s);
        }
        if (slot.empty()) continue;
        std::string out = std::string("in:") + ggml_op_desc(n) + "." + slot;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!n->src[s] || n->src[s] == t) continue;
            const std::string other = real_name(n->src[s]);
            if (!other.empty()) return out + "@" + other;
        }
        return out;
    }
    return "in:unused";
}

} // namespace

bool is_auto_tensor_name(const std::string & name) {
    std::string s = name;
    for (bool stripped = true; stripped;) {
        stripped = false;
        for (const char * sfx : kDerivedSuffixes) {
            const size_t n = std::strlen(sfx);
            if (s.size() >= n && s.compare(s.size() - n, n, sfx) == 0) {
                s.resize(s.size() - n);
                stripped = true;
            }
        }
    }
    return s.empty() || is_ggml_index_name(s, "leaf_") || is_ggml_index_name(s, "node_");
}

void BackendFree::operator()(ggml_backend_t backend) const { ggml_backend_free(backend); }

BackendPtr recording_backend_new() {
    g_buft.device = &g_device;
    auto recorder = std::make_unique<Recorder>();
    auto backend  = std::make_unique<ggml_backend>(ggml_backend{ &g_guid, kBackendIface, &g_device, recorder.get() });
    recorder.release(); // now owned through backend->context, freed in backend_free
    return BackendPtr(backend.release());
}

bool recording_backend_is(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, &g_guid);
}

void recording_start(ggml_backend_t backend) {
    Recorder & rec = recorder_of(backend);
    rec.recording = true;
    rec.n_graphs = 0;
    rec.text.clear();
}

std::string recording_stop(ggml_backend_t backend) {
    Recorder & rec = recorder_of(backend);
    rec.recording = false;
    return std::move(rec.text);
}

void recording_pause(ggml_backend_t backend) { recorder_of(backend).recording = false; }

void recording_resume(ggml_backend_t backend) { recorder_of(backend).recording = true; }

void recording_set_pointer_scan(bool on) { g_pointer_scan = on; }

int recording_pointer_hits() { return g_pointer_hits; }

std::string serialize_graph(const ggml_cgraph * graph, int index) {
    std::unordered_map<const ggml_tensor *, std::string> ref;
    ref.reserve((size_t) (graph->n_leafs + graph->n_nodes) * 2);
    for (int i = 0; i < graph->n_leafs; ++i) ref[graph->leafs[i]] = "L" + std::to_string(i);
    for (int i = 0; i < graph->n_nodes; ++i) ref[graph->nodes[i]] = "N" + std::to_string(i);
    auto ref_of = [&](const ggml_tensor * t) -> std::string {
        if (!t) return "-";
        auto it = ref.find(t);
        // Every src and view root of a built graph is one of its leafs or nodes;
        // anything else is written by name so the difference shows up.
        return it != ref.end() ? it->second : "X:" + encode_name(t->name);
    };

    std::vector<MappedRange> ranges;
    if (g_pointer_scan) ranges = read_mapped_ranges();

    std::ostringstream os;
    os << "graph " << index << " leafs " << graph->n_leafs << " nodes " << graph->n_nodes << '\n';
    for (int i = 0; i < graph->n_leafs; ++i) {
        const ggml_tensor * t = graph->leafs[i];
        os << 'L' << i << ' ' << encode_name(leaf_name(graph, t).c_str()) << ' ' << ggml_type_name(t->type)
           << ' ' << join4(t->ne) << '\n';
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * t = graph->nodes[i];
        if (g_pointer_scan) scan_op_params(t, index, i, ranges);
        int n_src = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) n_src = s + 1;
        }
        os << 'N' << i << ' ' << ggml_op_desc(t) << " p=" << encode_op_params(t)
           << ' ' << ggml_type_name(t->type) << " ne=" << join4(t->ne) << " nb=" << join4(t->nb)
           << " offs=" << t->view_offs << " vs=" << ref_of(t->view_src) << " src=";
        if (n_src == 0) os << '-';
        for (int s = 0; s < n_src; ++s) {
            if (s) os << ',';
            os << ref_of(t->src[s]);
        }
        os << '\n';
    }
    return os.str();
}

} // namespace luce_test::inkling2_fp
