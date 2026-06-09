// ============================================================================
// bb_segsort for BRKGA 3.0 — Pre-allocated, Uniform-Segment Optimized
//
// Key optimization: BRKGA has uniform segments (all chrom_len), so we:
//   1. Skip binning entirely (all segments go to one bin)
//   2. Pre-allocate all workspace (zero per-call cudaMalloc)
//   3. Dispatch directly to the right kernel based on chrom_len
//   4. Use a single stream (only one kernel fires)
//
// Original bb_segsort: Hou et al. (ICS 2017), Virginia Tech
// ============================================================================

#include <brkga3/kernels/sort_strategies.cuh>
#include <brkga3/kernels/sort.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

// Suppress warnings in auto-generated code
#pragma nv_diag_suppress 177  // unused variable
#pragma nv_diag_suppress 550  // set but not used

// Include bb_segsort kernel headers (auto-generated sorting networks)
#include "bb_segsort/bb_exch.h"
#include "bb_segsort/bb_comput_s.h"
// bb_comput_l.h needs thrust — only include if we might need > 2048
// #include "bb_segsort/bb_comput_l.h"

namespace brkga3 {

// ============================================================================
// Kernel: fill segment offsets for uniform segments
// d_segs[i] = i * chrom_len
// ============================================================================
__global__ void fillSegOffsets(int* d_segs, int chrom_len, int pop_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < pop_size)
        d_segs[idx] = idx * chrom_len;
}

// ============================================================================
// Kernel: fill identity mapping d_bin_ids[i] = i
// ============================================================================
__global__ void fillIotaInt(int* d_out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        d_out[idx] = idx;
}

// ============================================================================
// Workspace layout for bb_segsort pre-allocated buffers
//
// Total workspace bytes:
//   keysB:       total * sizeof(Gene)
//   valsB:       total * sizeof(GeneIndex)
//   keys_work:   total * sizeof(Gene)       -- working copy of input
//   vals_work:   total * sizeof(GeneIndex)  -- iota values
//   d_segs:      pop_size * sizeof(int)     -- segment offsets
//   d_bin_ids:   pop_size * sizeof(int)     -- identity mapping [0..pop_size)
// ============================================================================

std::size_t queryBbSegSortTmpBytes(
    std::uint32_t pop_size,
    std::uint32_t chrom_len)
{
    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    std::size_t bytes = 0;
    bytes += total * sizeof(Gene);        // keysB
    bytes += total * sizeof(GeneIndex);   // valsB
    bytes += total * sizeof(Gene);        // keys_work
    bytes += total * sizeof(GeneIndex);   // vals_work
    bytes += pop_size * sizeof(int);      // d_segs
    bytes += pop_size * sizeof(int);      // d_bin_ids
    return bytes;
}

// ============================================================================
// Dispatch kernel for uniform segments (chrom_len determines which bin)
//
// Bin mapping (from bb_segsort):
//   0: size ≤ 1       copy
//   1: size = 2        gen_bk256_wp2_tc1_r2_r2_orig
//   2: size 3-4       gen_bk128_wp2_tc2_r3_r4_orig
//   3: size 5-8       gen_bk128_wp2_tc4_r5_r8_orig
//   4: size 9-16      gen_bk128_wp4_tc4_r9_r16_strd
//   5: size 17-32     gen_bk128_wp8_tc4_r17_r32_strd
//   6: size 33-64     gen_bk128_wp16_tc4_r33_r64_strd
//   7: size 65-128    gen_bk256_wp8_tc16_r65_r128_strd
//   8: size 129-256   gen_bk256_wp32_tc8_r129_r256_strd
//   9: size 257-512   gen_bk128_tc4_r257_r512_orig
//  10: size 513-1024  gen_bk256_tc4_r513_r1024_orig
//  11: size 1025-2048 gen_bk512_tc4_r1025_r2048_orig
//  12: size > 2048    gen_grid_kern_r2049 (NOT supported in prealloc mode)
// ============================================================================

static void dispatchUniformKernel(
    cudaStream_t stream,
    float*      keys_d,
    int*        vals_d,
    float*      keysB_d,
    int*        valsB_d,
    int         n,
    int*        d_segs,
    int*        d_bin_ids,
    int         pop_size,
    int         chrom_len)
{
    // For uniform segments: bin_size = pop_size, length = pop_size
    int subwarp_num = pop_size;
    int subwarp_size, factor;
    dim3 blocks(256, 1, 1);
    dim3 grids(1, 1, 1);

    if (chrom_len <= 1) {
        // Bin 0: copy
        blocks.x = 256;
        grids.x = (subwarp_num + blocks.x - 1) / blocks.x;
        gen_copy<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 2) {
        // Bin 1
        blocks.x = 256;
        subwarp_size = 2;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk256_wp2_tc1_r2_r2_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 4) {
        // Bin 2
        blocks.x = 128;
        subwarp_size = 2;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk128_wp2_tc2_r3_r4_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 8) {
        // Bin 3
        blocks.x = 128;
        subwarp_size = 2;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk128_wp2_tc4_r5_r8_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 16) {
        // Bin 4
        blocks.x = 128;
        subwarp_size = 4;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk128_wp4_tc4_r9_r16_strd<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 32) {
        // Bin 5
        blocks.x = 128;
        subwarp_size = 8;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk128_wp8_tc4_r17_r32_strd<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 64) {
        // Bin 6
        blocks.x = 128;
        subwarp_size = 16;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk128_wp16_tc4_r33_r64_strd<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 128) {
        // Bin 7
        blocks.x = 256;
        subwarp_size = 8;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk256_wp8_tc16_r65_r128_strd<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 256) {
        // Bin 8
        blocks.x = 256;
        subwarp_size = 32;
        factor = blocks.x / subwarp_size;
        grids.x = (subwarp_num + factor - 1) / factor;
        gen_bk256_wp32_tc8_r129_r256_strd<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 512) {
        // Bin 9
        blocks.x = 128;
        grids.x = subwarp_num;
        gen_bk128_tc4_r257_r512_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 1024) {
        // Bin 10
        blocks.x = 256;
        grids.x = subwarp_num;
        gen_bk256_tc4_r513_r1024_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else if (chrom_len <= 2048) {
        // Bin 11
        blocks.x = 512;
        grids.x = subwarp_num;
        gen_bk512_tc4_r1025_r2048_orig<<<grids, blocks, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            n, d_segs, d_bin_ids, subwarp_num, pop_size);
    }
    else {
        std::fprintf(stderr, "bb_segsort_prealloc: chrom_len > 2048 not supported\n");
    }
}

// ============================================================================
// Public API: sortGenesBbSegSort
//
// Pre-allocated bb_segsort for uniform segments.
// Workspace must be at least queryBbSegSortTmpBytes() bytes.
//
// On first call (or when pop_size/chrom_len change), initializes d_segs
// and d_bin_ids inside the workspace. These are persistent across calls.
// ============================================================================

// Track last-initialized parameters to avoid re-initializing workspace
static std::uint32_t s_last_pop_size = 0;
static std::uint32_t s_last_chrom_len = 0;

void sortGenesBbSegSort(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    void*            d_tmp,
    std::size_t      tmp_bytes,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    int n = static_cast<int>(total);

    // Parse workspace layout
    char* ptr = static_cast<char*>(d_tmp);
    Gene*      keysB     = reinterpret_cast<Gene*>(ptr);
    ptr += total * sizeof(Gene);
    GeneIndex* valsB     = reinterpret_cast<GeneIndex*>(ptr);
    ptr += total * sizeof(GeneIndex);
    Gene*      keys_work = reinterpret_cast<Gene*>(ptr);
    ptr += total * sizeof(Gene);
    GeneIndex* vals_work = reinterpret_cast<GeneIndex*>(ptr);
    ptr += total * sizeof(GeneIndex);
    int*       d_segs    = reinterpret_cast<int*>(ptr);
    ptr += pop_size * sizeof(int);
    int*       d_bin_ids = reinterpret_cast<int*>(ptr);

    // Initialize persistent workspace data if needed
    if (pop_size != s_last_pop_size || chrom_len != s_last_chrom_len) {
        dim3 blk(256);
        dim3 grd((pop_size + 255) / 256);
        fillSegOffsets<<<grd, blk, 0, stream>>>(d_segs, chrom_len, pop_size);
        fillIotaInt<<<grd, blk, 0, stream>>>(d_bin_ids, pop_size);
        BRKGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        s_last_pop_size = pop_size;
        s_last_chrom_len = chrom_len;
    }

    // Step 1: Copy input keys to working buffer (bb_segsort reads from keys_d)
    BRKGA_CUDA_CHECK(cudaMemcpyAsync(keys_work, d_keys_in,
        total * sizeof(Gene), cudaMemcpyDeviceToDevice, stream));

    // Step 2: Fill iota values for permutation tracking
    fillIotaMod(stream, vals_work, static_cast<std::uint32_t>(total), chrom_len);

    // Step 3: Dispatch the single kernel for this chrom_len
    // bb_segsort kernels use (float*, int*); GeneIndex is uint32_t — same size, safe cast
    dispatchUniformKernel(stream,
        keys_work, reinterpret_cast<int*>(vals_work),
        keysB, reinterpret_cast<int*>(valsB),
        n, d_segs, d_bin_ids, pop_size, chrom_len);

    // Step 4: Copy permutation result to output
    // (kernels write sorted values to valsB)
    BRKGA_CUDA_CHECK(cudaMemcpyAsync(d_values_out, valsB,
        total * sizeof(GeneIndex), cudaMemcpyDeviceToDevice, stream));
}

} // namespace brkga3
