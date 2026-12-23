#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/stream.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace engram;

void test_vmm_ram_park_roundtrip() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        ENGRAM_TEST_SKIP("no CUDA device available");
    }
    if (!os::supports_vmm_ram_parking()) {
        ENGRAM_TEST_SKIP("VMM RAM parking not supported on this OS");
    }

    cuda::OwnedStream stream = cuda::OwnedStream::create();
    cuda::Heap heap;
    constexpr std::size_t k_bytes = std::size_t{4} << 20;
    heap.reserve(k_bytes * 2);
    if (!heap.can_park_to_host()) {
        ENGRAM_TEST_SKIP("CUDA VMM not supported on this device");
    }

    const std::size_t count = k_bytes / sizeof(uint32_t);
    std::vector<uint32_t> pattern(count);
    for (std::size_t i = 0; i < count; ++i) {
        pattern[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
    }

    void* ptr = heap.alloc(k_bytes, 256);
    ENGRAM_TEST_CHECK(ptr != nullptr);
    CUDA_CHECK(cudaMemcpyAsync(ptr, pattern.data(), k_bytes, cudaMemcpyHostToDevice, stream.get()));
    cuda::sync_setup(stream.get());

    ENGRAM_TEST_CHECK(heap.park_to_host(stream.get(), std::size_t{1} << 28));
    ENGRAM_TEST_CHECK(heap.is_parked());
    ENGRAM_TEST_CHECK(heap.parked_bytes() >= k_bytes);

    ENGRAM_TEST_CHECK(heap.restore_from_host(stream.get()));
    ENGRAM_TEST_CHECK(!heap.is_parked());
    ENGRAM_TEST_EQ(heap.parked_bytes(), std::size_t{0});

    std::vector<uint32_t> readback(count, 0);
    CUDA_CHECK(cudaMemcpyAsync(readback.data(), ptr, k_bytes, cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_download(stream.get());
    ENGRAM_TEST_CHECK(readback == pattern);
}

}  // namespace

int main() {
    return engram::test::run("vmm_ram_park", [] { test_vmm_ram_park_roundtrip(); });
}
