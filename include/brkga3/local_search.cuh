#pragma once

#include "types.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>

namespace brkga3 {

// ============================================================================
// GpuLocalSearch — abstract interface for GPU-based local search
//
// The user implements a concrete subclass that:
//   1. Uploads problem data to GPU in initialize()
//   2. Launches custom CUDA kernels in apply() to improve solutions
//   3. Frees GPU resources in finalize()
//
// Key contract (same as GpuDecoder):
//   - apply() must launch ALL work on the provided stream
//   - apply() must NOT call cudaDeviceSynchronize or cudaStreamSynchronize
//   - The framework calls apply() after decode + sort each generation
//
// The local search may:
//   - Read d_fitness_idx to identify elite chromosomes by rank
//   - Modify d_permutations (PERMUTATION mode) or d_genes_soa (CHROMOSOME mode)
//     to reflect improved solutions
//   - Modify d_fitness to reflect the improved objective values
//   - Modify d_chromosomes (random keys, AoS layout) to persist improvements
//     across generations through elitism
//
// After apply() returns, the framework automatically re-sorts fitness values.
//
// Memory layouts (same as GpuDecoder):
//   d_chromosomes[chrom_i * chrom_len + gene_j]       — AoS (evolution storage)
//   d_genes_soa[gene_j * pop_size + chrom_i]          — SoA (CHROMOSOME mode)
//   d_permutations[chrom_i * chrom_len + rank_k]      — permutation (PERMUTATION mode)
//   d_fitness[chrom_i]                                 — fitness per chromosome
//   d_fitness_idx[rank]                                — chromosome index at rank
// ============================================================================

class GpuLocalSearch {
public:
    virtual ~GpuLocalSearch() = default;

    // Called once per GPU after all GPU memory is allocated.
    // Upload problem-specific data (e.g., distance matrix) here.
    virtual void initialize(int gpu_id,
                            std::uint32_t chromosome_length,
                            std::uint32_t population_size) = 0;

    // Apply local search to improve solutions in the population.
    //
    // Parameters:
    //   stream            — launch all kernels on this stream
    //   population_size   — number of chromosomes in the population
    //   chromosome_length — number of genes per chromosome
    //   num_elites        — number of elite chromosomes (top-ranked)
    //   d_chromosomes     — [pop_size x chrom_len] AoS layout, mutable
    //                       modify to persist improvements across generations
    //   d_genes_soa       — [chrom_len x pop_size] SoA layout (CHROMOSOME mode)
    //                       nullptr if using PERMUTATION mode
    //   d_permutations    — [pop_size x chrom_len] permutation indices (PERMUTATION mode)
    //                       nullptr if using CHROMOSOME mode
    //   d_fitness         — [pop_size] fitness values, mutable
    //   d_fitness_idx     — [pop_size] rank -> chromosome index (read-only)
    //                       d_fitness_idx[0] is the best chromosome index
    //
    virtual void apply(cudaStream_t stream,
                       std::uint32_t population_size,
                       std::uint32_t chromosome_length,
                       std::uint32_t num_elites,
                       Gene*            d_chromosomes,
                       Gene*            d_genes_soa,
                       GeneIndex*       d_permutations,
                       Fitness*         d_fitness,
                       const GeneIndex* d_fitness_idx) = 0;

    // Called once at shutdown before GPU memory is freed.
    virtual void finalize() = 0;
};

} // namespace brkga3
