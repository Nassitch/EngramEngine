#include "models/nemochonk/rtr_experts.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "weights/repack_rtr.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>

namespace engram::models::nemochonk {
namespace {

constexpr int k_batch_experts = 32;
constexpr unsigned k_max_threads = 12;

}  // namespace

kernels::Expert load_rtr_layer(const RtrLayer& layer, int hidden, int inter,
                               const kernels::RtrAux* aux_dev,
                               const std::function<void*(std::size_t)>& alloc_dev, Stream stream) {
    const int experts = static_cast<int>(layer.experts.size());
    std::vector<kernels::RtrExpertRef> refs(layer.experts.size());
    std::vector<std::size_t> dst_off(layer.experts.size());
    std::size_t off = 0;
    std::size_t batch_max = 0;
    std::size_t batch_bytes = 0;
    for (int e = 0; e < experts; ++e) {
        const RtrExpertRecord& r = layer.experts[static_cast<std::size_t>(e)];
        dst_off[static_cast<std::size_t>(e)] = off;
        const std::size_t down = off + kernels::rtr_matrix_bytes(r.bits4, inter, hidden);
        refs[static_cast<std::size_t>(e)] =
            kernels::RtrExpertRef{static_cast<uint32_t>(off / kernels::k_rtr_align),
                                  static_cast<uint32_t>(down / kernels::k_rtr_align),
                                  static_cast<uint32_t>(r.bits4), 0u};
        if (e % k_batch_experts == 0) batch_bytes = 0;
        batch_bytes += r.bytes;
        batch_max = std::max(batch_max, batch_bytes);
        off += r.bytes;
    }

    auto* dev = static_cast<std::byte*>(alloc_dev(layer.bytes));
    auto* dev_refs = alloc_dev(refs.size() * sizeof(kernels::RtrExpertRef));
    CUDA_CHECK(cudaMemcpyAsync(dev_refs, refs.data(), refs.size() * sizeof(kernels::RtrExpertRef),
                               cudaMemcpyHostToDevice, stream));

    auto pinned = cuda::try_pin(batch_max);
    cuda::PinnedHost staging =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(batch_max);
    auto* host = static_cast<std::byte*>(staging.data());
    const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, k_max_threads);
    for (int first = 0; first < experts; first += k_batch_experts) {
        const int last = std::min(experts, first + k_batch_experts);
        const std::size_t base = dst_off[static_cast<std::size_t>(first)];
        std::atomic<int> next{first};
        std::mutex err_mu;
        std::exception_ptr err;
        auto work = [&] {
            try {
                std::ifstream in(layer.file, std::ios::binary);
                std::vector<std::byte> raw;
                for (int e = next.fetch_add(1); e < last; e = next.fetch_add(1)) {
                    const RtrExpertRecord& r = layer.experts[static_cast<std::size_t>(e)];
                    raw.resize(r.bytes);
                    in.seekg(static_cast<std::streamoff>(r.file_offset));
                    in.read(reinterpret_cast<char*>(raw.data()),
                            static_cast<std::streamsize>(r.bytes));
                    ENGRAM_CHECK(in.good(), "nemochonk::rtr: read failed: " + layer.file.string());
                    weights::repack_rtr_expert(raw.data(),
                                               host + (dst_off[static_cast<std::size_t>(e)] - base),
                                               hidden, inter, r.bits4);
                }
            } catch (...) {
                const std::lock_guard<std::mutex> lock(err_mu);
                if (!err) err = std::current_exception();
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
        if (err) std::rethrow_exception(err);
        const std::size_t end = last < experts ? dst_off[static_cast<std::size_t>(last)] : off;
        CUDA_CHECK(
            cudaMemcpyAsync(dev + base, host, end - base, cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    }

    kernels::Expert ex{};
    ex.gate_up = kernels::GateUpLayout::nongated;
    ex.w13_format = kernels::ExpertFormat::rtr;
    ex.w2_format = kernels::ExpertFormat::rtr;
    ex.w13 = dev;
    ex.w2 = dev;
    ex.w13_scale = dev_refs;
    ex.w2_scale = aux_dev;
    return ex;
}

}  // namespace engram::models::nemochonk
