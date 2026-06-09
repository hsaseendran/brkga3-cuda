#include <brkga3/kernels/sort.cuh>
#include <brkga3/kernels/sort_strategies.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

namespace brkga3 {

// ============================================================================
// Sort A: Fitness ranking via CUB DeviceRadixSort
// ============================================================================

void sortFitness(
    cudaStream_t    stream,
    Fitness*        d_keys_out,
    GeneIndex*      d_values_out,
    const Fitness*  d_keys_in,
    const GeneIndex* d_values_in,
    void*           d_tmp,
    std::size_t     tmp_bytes,
    std::uint32_t   pop_size)
{
    BRKGA_CUDA_CHECK(
        cub::DeviceRadixSort::SortPairs(
            d_tmp, tmp_bytes,
            d_keys_in, d_keys_out,
            d_values_in, d_values_out,
            static_cast<int>(pop_size),
            0,                              // begin_bit
            sizeof(Fitness) * 8,            // end_bit (all bits of float)
            stream));
}

std::size_t querySortFitnessTmpBytes(std::uint32_t pop_size) {
    std::size_t tmp_bytes = 0;
    BRKGA_CUDA_CHECK(
        cub::DeviceRadixSort::SortPairs(
            nullptr, tmp_bytes,
            static_cast<const Fitness*>(nullptr),
            static_cast<Fitness*>(nullptr),
            static_cast<const GeneIndex*>(nullptr),
            static_cast<GeneIndex*>(nullptr),
            static_cast<int>(pop_size),
            0, sizeof(Fitness) * 8,
            static_cast<cudaStream_t>(nullptr)));
    return tmp_bytes;
}

// ============================================================================
// Sort B: Gene permutation — hybrid dispatch
//
// For chrom_len <= 1024: uses BlockRadixSort (one block per segment).
//   - Single kernel launch, fused iota, zero temp storage.
//   - Reads d_keys_in directly; d_keys_out, d_values_in, d_tmp are unused.
//
// For chrom_len > 1024: uses Tiled BlockRadixSort + Merge Path.
//   - Sorts 1024-element tiles, then merges with shared-memory merge path.
//   - No performance cliffs (unlike CUB DeviceSegmentedSort).
//   - d_keys_out used as scratch for sorted keys; d_values_in unused.
// ============================================================================

void sortGenesSegmented(
    cudaStream_t     stream,
    Gene*            d_keys_out,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    const GeneIndex* /*d_values_in*/,
    void*            d_tmp,
    std::size_t      tmp_bytes,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    if (chrom_len <= 1024) {
        // BlockRadixSort: single kernel, fused iota, no temp storage.
        // Only d_values_out and d_keys_in are used.
        sortGenesBlockRadix(stream, d_values_out, d_keys_in,
                            pop_size, chrom_len);
    } else {
        // Tiled merge sort: sorts 1024-element tiles then merges.
        // d_keys_out is used as scratch for sorted keys.
        sortGenesTiledMerge(stream, d_values_out, d_keys_in,
                            d_keys_out, d_tmp, tmp_bytes,
                            pop_size, chrom_len);
    }
}

std::size_t querySortGenesSegmentedTmpBytes(
    std::uint32_t pop_size,
    std::uint32_t chrom_len)
{
    if (chrom_len <= 1024) {
        return 0;
    }
    return queryTiledMergeTmpBytes(pop_size, chrom_len);
}

// ============================================================================
// Iota kernels
// ============================================================================

__global__ void iotaKernel(GeneIndex* d_out, std::uint32_t n) {
    std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_out[idx] = idx;
    }
}

__global__ void iotaModKernel(GeneIndex* d_out, std::uint32_t n,
                              std::uint32_t mod) {
    std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_out[idx] = idx % mod;
    }
}

void fillIota(cudaStream_t stream, GeneIndex* d_out, std::uint32_t n) {
    constexpr std::uint32_t BLOCK = 256;
    std::uint32_t grid = (n + BLOCK - 1) / BLOCK;
    iotaKernel<<<grid, BLOCK, 0, stream>>>(d_out, n);
    BRKGA_CUDA_CHECK_LAST();
}

void fillIotaMod(cudaStream_t stream, GeneIndex* d_out, std::uint32_t n,
                 std::uint32_t mod) {
    constexpr std::uint32_t BLOCK = 256;
    std::uint32_t grid = (n + BLOCK - 1) / BLOCK;
    iotaModKernel<<<grid, BLOCK, 0, stream>>>(d_out, n, mod);
    BRKGA_CUDA_CHECK_LAST();
}

} // namespace brkga3
