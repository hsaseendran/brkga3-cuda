#pragma once

#include "../types.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace brkga3 {

// ============================================================================
// Strategy: CUB BlockRadixSort — one block per segment
//
// Each CUDA block sorts one chromosome's genes to produce a permutation.
// Advantages over CUB DeviceSegmentedSort:
//   - Single kernel launch (no memcpy, no fillIotaMod)
//   - Zero temporary storage
//   - No performance cliffs (block config fixed per run)
//   - Fuses iota generation inline
// ============================================================================

void sortGenesBlockRadix(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,   // [pop_size * chrom_len] permutation output
    const Gene*      d_keys_in,      // [pop_size * chrom_len] chromosome genes (read-only)
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

// ============================================================================
// Strategy: Tiled BlockRadixSort + Merge Path
//
// For chrom_len > 1024: sorts 1024-element tiles with BlockRadixSort, then
// merges them with iterative merge-path passes. No performance cliffs.
//   - Phase 1: one block per tile using BlockRadixSort
//   - Phase 2: ceil(log2(tiles)) merge passes using merge path
//   - Requires temporary storage (2 key buffers + 1 value buffer)
// ============================================================================

void sortGenesTiledMerge(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,   // [pop_size * chrom_len] permutation output
    const Gene*      d_keys_in,      // [pop_size * chrom_len] chromosome genes (read-only)
    Gene*            d_keys_scratch, // [pop_size * chrom_len] scratch for sorted keys
    void*            d_tmp,          // temporary storage (keys_b + vals_tmp)
    std::size_t      tmp_bytes,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

// Returns temp bytes needed EXCLUDING d_keys_scratch (which is provided separately).
std::size_t queryTiledMergeTmpBytes(
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

// ============================================================================
// Strategy: Key-Packed CUB DeviceRadixSort (non-segmented)
//
// Packs (segment_id << 32 | gene_bits) into 64-bit composite keys,
// sorts the entire array as one flat radix sort using CUB DeviceRadixSort.
// Since all segments are equal-sized, output values form the permutation.
//   - No segmented sort cliffs (uses highly-optimized non-segmented radix sort)
//   - O(ceil(end_bit/8)) passes where end_bit = 32 + ceil(log2(pop_size))
//   - Requires temp storage for 64-bit keys, 32-bit values, and CUB internal
// ============================================================================

void sortGenesKeyPacked(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,   // [pop_size * chrom_len] permutation output
    const Gene*      d_keys_in,      // [pop_size * chrom_len] chromosome genes (read-only)
    void*            d_tmp,          // temporary storage
    std::size_t      tmp_bytes,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

std::size_t queryKeyPackedTmpBytes(
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

// ============================================================================
// Strategy: bb_segsort (Hou et al., ICS 2017) — Pre-allocated
//
// Original bb_segsort with cudaMalloc/cudaFree removed. All workspace
// is pre-allocated. Optimized for uniform segments (all same chrom_len):
// skips binning entirely and dispatches directly to the correct kernel.
//   - Supports chrom_len <= 2048
//   - Sorting-network based (comparison sort, not radix)
//   - 13-bin dispatch in original; single-bin for uniform segments
// ============================================================================

void sortGenesBbSegSort(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,   // [pop_size * chrom_len] permutation output
    const Gene*      d_keys_in,      // [pop_size * chrom_len] chromosome genes (read-only)
    void*            d_tmp,          // temporary storage
    std::size_t      tmp_bytes,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

std::size_t queryBbSegSortTmpBytes(
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len);

} // namespace brkga3
