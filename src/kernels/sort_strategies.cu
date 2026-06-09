#include <brkga3/kernels/sort_strategies.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace brkga3 {

// ============================================================================
// BlockRadixSort kernel: one block sorts one segment (chromosome)
//
// Template parameters:
//   BLOCK_THREADS   — threads per block (128 works well on Ada Lovelace)
//   ITEMS_PER_THREAD — items each thread holds; tile size = BT * IPT
//
// The kernel reads gene keys directly from d_keys_in (no copy needed),
// generates iota indices inline (no fillIotaMod needed), sorts using
// CUB's BlockRadixSort, and writes the permutation to d_values_out.
// ============================================================================

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void blockRadixSortKernel(
    GeneIndex*    __restrict__ d_values_out,
    const Gene*   __restrict__ d_keys_in,
    std::uint32_t chrom_len)
{
    // Each block handles one segment (one chromosome)
    const std::uint32_t seg_offset = blockIdx.x * chrom_len;
    const Gene*    seg_keys_in  = d_keys_in    + seg_offset;
    GeneIndex*     seg_vals_out = d_values_out + seg_offset;

    // CUB types
    using BlockRadixSortT = cub::BlockRadixSort<
        Gene, BLOCK_THREADS, ITEMS_PER_THREAD, GeneIndex>;
    using BlockLoadKeysT = cub::BlockLoad<
        Gene, BLOCK_THREADS, ITEMS_PER_THREAD, cub::BLOCK_LOAD_TRANSPOSE>;
    using BlockStoreValsT = cub::BlockStore<
        GeneIndex, BLOCK_THREADS, ITEMS_PER_THREAD, cub::BLOCK_STORE_TRANSPOSE>;

    // Shared memory union — phases don't overlap
    __shared__ union {
        typename BlockLoadKeysT::TempStorage  load_keys;
        typename BlockRadixSortT::TempStorage sort;
        typename BlockStoreValsT::TempStorage store_vals;
    } smem;

    // Per-thread arrays
    Gene      keys[ITEMS_PER_THREAD];
    GeneIndex vals[ITEMS_PER_THREAD];

    // Load keys from global memory with out-of-bounds padding
    // Sentinel value 1.0f pushes padding elements to the end (genes are in (0,1])
    BlockLoadKeysT(smem.load_keys).Load(
        seg_keys_in, keys, static_cast<int>(chrom_len), 1.0f);
    __syncthreads();

    // Generate iota values inline (no separate kernel launch)
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int idx = threadIdx.x * ITEMS_PER_THREAD + i;
        vals[i] = static_cast<GeneIndex>(idx);
    }

    // Sort ascending by key — radix sort on all 32 bits of float
    BlockRadixSortT(smem.sort).Sort(keys, vals);
    __syncthreads();

    // Store only the permutation indices (values), not the sorted keys
    BlockStoreValsT(smem.store_vals).Store(
        seg_vals_out, vals, static_cast<int>(chrom_len));
}

// ============================================================================
// Dispatch function — selects template instantiation based on chrom_len
// ============================================================================

void sortGenesBlockRadix(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    dim3 grid(pop_size);

    if (chrom_len <= 128) {
        blockRadixSortKernel<128, 1><<<grid, 128, 0, stream>>>(
            d_values_out, d_keys_in, chrom_len);
    } else if (chrom_len <= 256) {
        blockRadixSortKernel<128, 2><<<grid, 128, 0, stream>>>(
            d_values_out, d_keys_in, chrom_len);
    } else if (chrom_len <= 512) {
        blockRadixSortKernel<128, 4><<<grid, 128, 0, stream>>>(
            d_values_out, d_keys_in, chrom_len);
    } else if (chrom_len <= 1024) {
        blockRadixSortKernel<128, 8><<<grid, 128, 0, stream>>>(
            d_values_out, d_keys_in, chrom_len);
    } else {
        std::fprintf(stderr,
            "sortGenesBlockRadix: chrom_len=%u exceeds 1024 (max for single-block sort)\n",
            chrom_len);
        std::abort();
    }

    BRKGA_CUDA_CHECK_LAST();
}

// ============================================================================
// Tiled Sort + Merge Path
// ============================================================================

// Merge path binary search: returns the number of elements from A that
// contribute to the first `diag` elements of the merged output of A and B.
__device__ __forceinline__
int mergePath(const Gene* A, int a_len, const Gene* B, int b_len, int diag)
{
    int lo = max(0, diag - b_len);
    int hi = min(diag, a_len);
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        int b_idx = diag - 1 - mid;
        if (b_idx >= 0 && A[mid] > B[b_idx])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// Tile sort kernel: sorts tiles of TILE_SIZE elements using BlockRadixSort.
// Writes BOTH sorted keys and permutation indices (merge needs keys).
template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void tileSortKernel(
    Gene*         __restrict__ d_keys_out,
    GeneIndex*    __restrict__ d_vals_out,
    const Gene*   __restrict__ d_keys_in,
    std::uint32_t chrom_len)
{
    constexpr int TILE_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD;

    std::uint32_t tiles_per_seg = (chrom_len + TILE_SIZE - 1) / TILE_SIZE;
    std::uint32_t seg_idx  = blockIdx.x / tiles_per_seg;
    std::uint32_t tile_idx = blockIdx.x % tiles_per_seg;

    std::uint32_t seg_off  = seg_idx * chrom_len;
    std::uint32_t tile_off = tile_idx * TILE_SIZE;
    std::uint32_t tile_len = min(static_cast<std::uint32_t>(TILE_SIZE),
                                 chrom_len - tile_off);

    const Gene* tile_in   = d_keys_in  + seg_off + tile_off;
    Gene*       tile_kout = d_keys_out + seg_off + tile_off;
    GeneIndex*  tile_vout = d_vals_out + seg_off + tile_off;

    using BlockRadixSortT = cub::BlockRadixSort<
        Gene, BLOCK_THREADS, ITEMS_PER_THREAD, GeneIndex>;
    using BlockLoadKeysT = cub::BlockLoad<
        Gene, BLOCK_THREADS, ITEMS_PER_THREAD, cub::BLOCK_LOAD_TRANSPOSE>;
    using BlockStoreKeysT = cub::BlockStore<
        Gene, BLOCK_THREADS, ITEMS_PER_THREAD, cub::BLOCK_STORE_TRANSPOSE>;
    using BlockStoreValsT = cub::BlockStore<
        GeneIndex, BLOCK_THREADS, ITEMS_PER_THREAD, cub::BLOCK_STORE_TRANSPOSE>;

    __shared__ union {
        typename BlockLoadKeysT::TempStorage  load;
        typename BlockRadixSortT::TempStorage sort;
        typename BlockStoreKeysT::TempStorage store_keys;
        typename BlockStoreValsT::TempStorage store_vals;
    } smem;

    Gene      keys[ITEMS_PER_THREAD];
    GeneIndex vals[ITEMS_PER_THREAD];

    BlockLoadKeysT(smem.load).Load(
        tile_in, keys, static_cast<int>(tile_len), 1.0f);
    __syncthreads();

    // Iota with segment-global indexing
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        vals[i] = static_cast<GeneIndex>(
            tile_off + threadIdx.x * ITEMS_PER_THREAD + i);
    }

    BlockRadixSortT(smem.sort).Sort(keys, vals);
    __syncthreads();

    BlockStoreKeysT(smem.store_keys).Store(
        tile_kout, keys, static_cast<int>(tile_len));
    __syncthreads();

    BlockStoreValsT(smem.store_vals).Store(
        tile_vout, vals, static_cast<int>(tile_len));
}

// Shared-memory merge pass kernel: merges adjacent sorted runs.
//
// Each block processes TILE = BLOCK_THREADS * ITEMS_PER_THREAD output elements:
//   1. Block-level merge path on global memory (2 binary searches per block)
//   2. Coalesced load of input portions into shared memory
//   3. Per-thread merge path in shared memory (fast, ~log2(TILE) comparisons)
//   4. Sequential merge from shared memory (ITEMS_PER_THREAD comparisons)
//   5. Transposed coalesced write to global memory
template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void mergePassKernel(
    Gene*            __restrict__ d_keys_out,
    GeneIndex*       __restrict__ d_vals_out,
    const Gene*      __restrict__ d_keys_in,
    const GeneIndex* __restrict__ d_vals_in,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len,
    std::uint32_t    run_len)
{
    constexpr int TILE = BLOCK_THREADS * ITEMS_PER_THREAD;

    // Shared memory: [A_keys(a_count) | sentinel | B_keys(b_count) | sentinel]
    // Same layout for vals (no sentinels needed, but keeps indexing simple)
    __shared__ Gene      s_keys[TILE + 2];
    __shared__ GeneIndex s_vals[TILE + 2];

    std::uint32_t tiles_per_seg = (chrom_len + TILE - 1) / TILE;
    std::uint32_t seg_idx  = blockIdx.x / tiles_per_seg;
    std::uint32_t tile_idx = blockIdx.x % tiles_per_seg;

    if (seg_idx >= pop_size) return;

    std::uint32_t seg_off   = seg_idx * chrom_len;
    std::uint32_t out_start = tile_idx * TILE;
    std::uint32_t out_count = min(static_cast<std::uint32_t>(TILE),
                                  chrom_len - out_start);

    // Which merge pair does this output tile belong to?
    std::uint32_t pair_size = 2 * run_len;
    std::uint32_t pair_idx  = out_start / pair_size;
    std::uint32_t block_diag = out_start - pair_idx * pair_size;

    // Run boundaries within the segment
    std::uint32_t a_off = pair_idx * pair_size;
    std::uint32_t a_len = (a_off < chrom_len)
                         ? min(run_len, chrom_len - a_off) : 0u;
    std::uint32_t b_off = a_off + run_len;
    std::uint32_t b_len = (b_off < chrom_len)
                         ? min(run_len, chrom_len - b_off) : 0u;

    // Global memory pointers for runs A and B
    const Gene*      gA_k = d_keys_in + seg_off + a_off;
    const Gene*      gB_k = d_keys_in + seg_off + b_off;
    const GeneIndex* gA_v = d_vals_in + seg_off + a_off;
    const GeneIndex* gB_v = d_vals_in + seg_off + b_off;

    // Block-level merge path: find A/B ranges for this block's output
    int a_start = mergePath(gA_k, static_cast<int>(a_len),
                            gB_k, static_cast<int>(b_len),
                            static_cast<int>(block_diag));
    int b_start = static_cast<int>(block_diag) - a_start;

    int diag_end = min(static_cast<int>(block_diag + out_count),
                       static_cast<int>(a_len + b_len));
    int a_end = mergePath(gA_k, static_cast<int>(a_len),
                          gB_k, static_cast<int>(b_len), diag_end);
    int b_end = diag_end - a_end;

    int a_count = a_end - a_start;
    int b_count = b_end - b_start;

    // Coalesced load: A portion → s_keys[0..a_count), s_vals[0..a_count)
    for (int i = threadIdx.x; i < a_count; i += BLOCK_THREADS) {
        s_keys[i] = gA_k[a_start + i];
        s_vals[i] = gA_v[a_start + i];
    }
    // Coalesced load: B portion → s_keys[a_count+1..), s_vals[a_count+1..)
    for (int i = threadIdx.x; i < b_count; i += BLOCK_THREADS) {
        s_keys[a_count + 1 + i] = gB_k[b_start + i];
        s_vals[a_count + 1 + i] = gB_v[b_start + i];
    }
    // Sentinels to bound the sequential merge
    if (threadIdx.x == 0) {
        s_keys[a_count] = FLT_MAX;
        s_keys[a_count + 1 + b_count] = FLT_MAX;
    }
    __syncthreads();

    // Per-thread merge path in shared memory
    const Gene*      sA_k = s_keys;
    const Gene*      sB_k = s_keys + a_count + 1;
    const GeneIndex* sA_v = s_vals;
    const GeneIndex* sB_v = s_vals + a_count + 1;

    int t_diag = min(static_cast<int>(threadIdx.x) * ITEMS_PER_THREAD,
                     a_count + b_count);
    int ai = mergePath(sA_k, a_count, sB_k, b_count, t_diag);
    int bi = t_diag - ai;

    // Sequential merge: each thread produces ITEMS_PER_THREAD elements
    Gene      r_keys[ITEMS_PER_THREAD];
    GeneIndex r_vals[ITEMS_PER_THREAD];

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        if (sA_k[ai] <= sB_k[bi]) {
            r_keys[i] = sA_k[ai];
            r_vals[i] = sA_v[ai];
            ++ai;
        } else {
            r_keys[i] = sB_k[bi];
            r_vals[i] = sB_v[bi];
            ++bi;
        }
    }
    __syncthreads();

    // Transposed store via shared memory for coalesced global writes
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int pos = static_cast<int>(threadIdx.x) * ITEMS_PER_THREAD + i;
        s_keys[pos] = r_keys[i];
        s_vals[pos] = r_vals[i];
    }
    __syncthreads();

    // Coalesced write to global memory
    Gene*      out_k = d_keys_out + seg_off + out_start;
    GeneIndex* out_v = d_vals_out + seg_off + out_start;
    for (int i = threadIdx.x; i < static_cast<int>(out_count);
         i += BLOCK_THREADS) {
        out_k[i] = s_keys[i];
        out_v[i] = s_vals[i];
    }
}

// Internal dispatch: parameterized by sort tile and merge tile sizes.
template <int SORT_BT, int SORT_IPT, int MERGE_BT, int MERGE_IPT>
static void tiledMergeImpl(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    Gene*            d_keys_scratch,
    void*            d_tmp,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    constexpr std::uint32_t SORT_TILE  = SORT_BT * SORT_IPT;
    constexpr int           MERGE_TILE = MERGE_BT * MERGE_IPT;

    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    std::uint32_t tiles_per_seg = (chrom_len + SORT_TILE - 1) / SORT_TILE;

    Gene*      keys_a   = d_keys_scratch;
    Gene*      keys_b   = static_cast<Gene*>(d_tmp);
    GeneIndex* vals_tmp  = reinterpret_cast<GeneIndex*>(keys_b + total);

    // Phase 1: tile sort
    std::uint32_t total_tiles = pop_size * tiles_per_seg;
    tileSortKernel<SORT_BT, SORT_IPT>
        <<<total_tiles, SORT_BT, 0, stream>>>(
            keys_a, d_values_out, d_keys_in, chrom_len);
    BRKGA_CUDA_CHECK_LAST();

    // Phase 2: iterative merge passes
    Gene*      read_keys  = keys_a;
    GeneIndex* read_vals  = d_values_out;
    Gene*      write_keys = keys_b;
    GeneIndex* write_vals = vals_tmp;

    std::uint32_t merge_grid =
        pop_size * ((chrom_len + MERGE_TILE - 1) / MERGE_TILE);

    for (std::uint32_t run_len = SORT_TILE; run_len < chrom_len; run_len *= 2) {
        mergePassKernel<MERGE_BT, MERGE_IPT>
            <<<merge_grid, MERGE_BT, 0, stream>>>(
                write_keys, write_vals,
                read_keys, read_vals,
                pop_size, chrom_len, run_len);
        BRKGA_CUDA_CHECK_LAST();

        std::swap(read_keys, write_keys);
        std::swap(read_vals, write_vals);
    }

    if (read_vals != d_values_out) {
        BRKGA_CUDA_CHECK(cudaMemcpyAsync(
            d_values_out, read_vals,
            total * sizeof(GeneIndex),
            cudaMemcpyDeviceToDevice, stream));
    }
}

void sortGenesTiledMerge(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    Gene*            d_keys_scratch,
    void*            d_tmp,
    std::size_t      /*tmp_bytes*/,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    // Use larger tiles for large segments to reduce merge passes.
    // chrom_len > 8192:  8192-element tiles (1024×8), 3 passes for 50K
    // chrom_len > 4096:  4096-element tiles (256×16), 4 passes for 50K
    // chrom_len > 1024:  2048-element tiles (256×8),  5 passes for 50K
    // chrom_len ≤ 1024:  should use BlockRadixSort instead
    if (chrom_len > 8192) {
        tiledMergeImpl<512, 16, 256, 4>(
            stream, d_values_out, d_keys_in, d_keys_scratch, d_tmp,
            pop_size, chrom_len);
    } else if (chrom_len > 4096) {
        tiledMergeImpl<256, 16, 256, 4>(
            stream, d_values_out, d_keys_in, d_keys_scratch, d_tmp,
            pop_size, chrom_len);
    } else {
        tiledMergeImpl<256, 8, 256, 4>(
            stream, d_values_out, d_keys_in, d_keys_scratch, d_tmp,
            pop_size, chrom_len);
    }
}

std::size_t queryTiledMergeTmpBytes(
    std::uint32_t pop_size,
    std::uint32_t chrom_len)
{
    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    // keys_b + vals_tmp (keys_a is provided separately as d_keys_scratch)
    return total * (sizeof(Gene) + sizeof(GeneIndex));
}

// ============================================================================
// Key-Packed CUB DeviceRadixSort
//
// Packs (segment_id << 32 | gene_bits) into 64-bit composite keys and sorts
// the entire pop_size*chrom_len array as one flat radix sort. Since all
// segments are equal-sized, the sorted values array directly forms the
// permutation output.
// ============================================================================

// Kernel to build composite 64-bit keys and iota values
__global__ void buildCompositeKeysKernel(
    std::uint64_t*   __restrict__ d_keys64,
    GeneIndex*       __restrict__ d_vals,
    const Gene*      __restrict__ d_genes,
    std::uint32_t    total,
    std::uint32_t    chrom_len)
{
    std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    std::uint32_t seg_id    = i / chrom_len;
    std::uint32_t local_idx = i % chrom_len;

    // Positive floats (0,1] sort correctly as unsigned integers
    std::uint32_t gene_bits = __float_as_uint(d_genes[i]);

    d_keys64[i] = (static_cast<std::uint64_t>(seg_id) << 32)
                | static_cast<std::uint64_t>(gene_bits);
    d_vals[i]   = local_idx;
}

// Compute the number of significant bits: 32 (gene) + ceil(log2(pop_size))
static int computeEndBit(std::uint32_t pop_size)
{
    int seg_bits = 0;
    std::uint32_t v = pop_size - 1;
    while (v > 0) { ++seg_bits; v >>= 1; }
    return 32 + seg_bits;  // gene bits + segment id bits
}

void sortGenesKeyPacked(
    cudaStream_t     stream,
    GeneIndex*       d_values_out,
    const Gene*      d_keys_in,
    void*            d_tmp,
    std::size_t      /*tmp_bytes*/,
    std::uint32_t    pop_size,
    std::uint32_t    chrom_len)
{
    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    int end_bit = computeEndBit(pop_size);

    // Layout within d_tmp:
    //   [keys64_in | keys64_out | vals_tmp | cub_tmp]
    auto* p = static_cast<char*>(d_tmp);
    auto* keys64_in  = reinterpret_cast<std::uint64_t*>(p);
    p += total * sizeof(std::uint64_t);
    auto* keys64_out = reinterpret_cast<std::uint64_t*>(p);
    p += total * sizeof(std::uint64_t);
    auto* vals_tmp   = reinterpret_cast<GeneIndex*>(p);
    p += total * sizeof(GeneIndex);
    // CUB temp starts here

    // Query CUB temp bytes
    std::size_t cub_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_bytes,
        keys64_in, keys64_out,
        static_cast<GeneIndex*>(nullptr), static_cast<GeneIndex*>(nullptr),
        static_cast<int>(total),
        0, end_bit, stream);

    void* cub_tmp = static_cast<void*>(p);

    // Step 1: Build composite keys and iota values
    constexpr int BT = 256;
    int grid = (static_cast<int>(total) + BT - 1) / BT;
    buildCompositeKeysKernel<<<grid, BT, 0, stream>>>(
        keys64_in, d_values_out, d_keys_in,
        static_cast<std::uint32_t>(total), chrom_len);
    BRKGA_CUDA_CHECK_LAST();

    // Step 2: Sort — use d_values_out as input values, vals_tmp as output
    cub::DeviceRadixSort::SortPairs(
        cub_tmp, cub_bytes,
        keys64_in, keys64_out,
        d_values_out, vals_tmp,
        static_cast<int>(total),
        0, end_bit, stream);
    BRKGA_CUDA_CHECK_LAST();

    // Step 3: Copy sorted values back to output
    BRKGA_CUDA_CHECK(cudaMemcpyAsync(
        d_values_out, vals_tmp,
        total * sizeof(GeneIndex),
        cudaMemcpyDeviceToDevice, stream));
}

std::size_t queryKeyPackedTmpBytes(
    std::uint32_t pop_size,
    std::uint32_t chrom_len)
{
    std::size_t total = static_cast<std::size_t>(pop_size) * chrom_len;
    int end_bit = computeEndBit(pop_size);

    // keys64_in + keys64_out + vals_tmp
    std::size_t fixed = total * (2 * sizeof(std::uint64_t) + sizeof(GeneIndex));

    // CUB internal temp
    std::size_t cub_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_bytes,
        static_cast<std::uint64_t*>(nullptr), static_cast<std::uint64_t*>(nullptr),
        static_cast<GeneIndex*>(nullptr), static_cast<GeneIndex*>(nullptr),
        static_cast<int>(total),
        0, end_bit, static_cast<cudaStream_t>(nullptr));

    return fixed + cub_bytes;
}

} // namespace brkga3
