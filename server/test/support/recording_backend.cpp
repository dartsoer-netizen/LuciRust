// SPDX-License-Identifier: Apache-2.0

#include "recording_backend.h"

#include "graph_fingerprint.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace luce_test {
namespace {

// ── Uploads ─────────────────────────────────────────────────────────────────
// set_tensor reaches the buffer, not the backend, and every recording backend
// shares one buffer type: the pending uploads live here, and the recording
// backend turns them on and off (see recording_backend.h).

uint64_t fnv1a64(const void * data, size_t size) {
    uint64_t h = 1469598103934665603ULL;
    const auto * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

struct Upload {
    const ggml_tensor * tensor; // borrowed; only compared with the next graph's tensors
    std::string         name;   // encoded at upload time
    size_t              offset;
    size_t              size;
    uint64_t            hash;
};

class UploadLog {
public:
    void set_on(bool on) { on_ = on; }

    void add(const ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
        if (!on_) return;
        pending_.push_back({ tensor, encode_tensor_name(tensor->name), offset, size, fnv1a64(data, size) });
    }

    // Writes the pending uploads as one block ending at `graph` (null: no
    // graph), numbering them from `next_index`, and clears them.
    std::string flush(const ggml_cgraph * graph, int graph_index, int & next_index) {
        std::string out;
        if (pending_.empty()) return out;
        const auto refs = graph ? refs_of(graph) : std::unordered_map<const ggml_tensor *, std::string>{};
        out = "uploads " + std::to_string(pending_.size()) + " graph " +
              (graph ? std::to_string(graph_index) : std::string("-")) + "\n";
        for (const Upload & u : pending_) {
            // A name check too: a tensor freed after its upload could share its
            // address with one of the graph's.
            auto it = refs.find(u.tensor);
            if (it != refs.end() && encode_tensor_name(it->first->name) != u.name) it = refs.end();
            char hash[17];
            std::snprintf(hash, sizeof(hash), "%016" PRIx64, u.hash);
            out += "U" + std::to_string(next_index++) + " " + (it != refs.end() ? it->second : "-") + " " + u.name +
                   " off=" + std::to_string(u.offset) + " size=" + std::to_string(u.size) + " fnv=" + hash + "\n";
        }
        pending_.clear();
        return out;
    }

private:
    // A tensor's L<i> / N<i> in `graph` (graph_fingerprint.h).
    static std::unordered_map<const ggml_tensor *, std::string> refs_of(const ggml_cgraph * graph) {
        std::unordered_map<const ggml_tensor *, std::string> refs;
        for (int i = 0; i < graph->n_leafs; ++i) refs.emplace(graph->leafs[i], "L" + std::to_string(i));
        for (int i = 0; i < graph->n_nodes; ++i) refs.emplace(graph->nodes[i], "N" + std::to_string(i));
        return refs;
    }

    bool                on_ = false;
    std::vector<Upload> pending_;
};

UploadLog g_uploads;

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
    g_uploads.add(tensor, data, offset, size);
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
    int         n_uploads = 0;
    std::string text;
    std::string uploads;

    void set_recording(bool on) {
        if (!on) uploads += g_uploads.flush(nullptr, -1, n_uploads);
        recording = on;
        g_uploads.set_on(on);
    }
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
        rec->uploads += g_uploads.flush(cgraph, rec->n_graphs, rec->n_uploads);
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

} // namespace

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
    rec.set_recording(false); // drops nothing: uploads are only pending while recording
    rec.n_graphs  = 0;
    rec.n_uploads = 0;
    rec.text.clear();
    rec.uploads.clear();
    rec.set_recording(true);
}

std::string recording_stop(ggml_backend_t backend) {
    Recorder & rec = recorder_of(backend);
    rec.set_recording(false);
    return std::move(rec.text);
}

std::string recording_uploads(ggml_backend_t backend) {
    Recorder & rec = recorder_of(backend);
    std::string out = std::move(rec.uploads);
    rec.uploads.clear();
    return out;
}

void recording_pause(ggml_backend_t backend) { recorder_of(backend).set_recording(false); }

void recording_resume(ggml_backend_t backend) { recorder_of(backend).set_recording(true); }

} // namespace luce_test
