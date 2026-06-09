#pragma once

#include <brkga3/local_search.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <vector>
#include <cstdint>

namespace tsp {

// ============================================================================
// TSP 2-opt Local Search — GPU-based, applied to elite chromosomes
//
// For each elite chromosome, performs a single pass of 2-opt improvement:
//   - Tries all (i, j) pairs where j > i+1
//   - If reversing the segment [i+1..j] reduces tour cost, applies the move
//   - Uses first-improvement strategy: applies each improving move immediately
//
// One thread per elite chromosome. For large instances, a warp-per-elite
// variant would be more efficient, but this keeps the example simple.
//
// After improving a permutation, the corresponding random keys (d_chromosomes)
// are reconstructed so the improvement persists through elitism.
// ============================================================================

// Reverse a segment [left..right] in-place in a permutation array.
__device__ void reverseSegment(brkga3::GeneIndex* perm,
                               unsigned left, unsigned right) {
    while (left < right) {
        brkga3::GeneIndex tmp = perm[left];
        perm[left] = perm[right];
        perm[right] = tmp;
        ++left;
        --right;
    }
}

// Compute full tour cost for a single permutation.
__device__ float computeTourCost(const brkga3::GeneIndex* perm,
                                  const float* d_dist,
                                  unsigned n) {
    float cost = 0.0f;
    for (unsigned i = 0; i < n; ++i) {
        unsigned from = perm[i];
        unsigned to   = perm[(i + 1) % n];
        cost += d_dist[from * n + to];
    }
    return cost;
}

// Reconstruct random keys from a permutation so that sorting the keys
// reproduces the permutation. gene[perm[rank]] = (rank + 0.5) / n.
__device__ void reconstructKeys(brkga3::Gene* chromosomes,
                                 const brkga3::GeneIndex* perm,
                                 unsigned n) {
    float inv_n = 1.0f / static_cast<float>(n);
    for (unsigned rank = 0; rank < n; ++rank) {
        chromosomes[perm[rank]] = (rank + 0.5f) * inv_n;
    }
}

__global__ void tsp2optKernel(
    brkga3::GeneIndex* __restrict__ d_perms,         // [pop_size x n], mutable
    brkga3::Gene*      __restrict__ d_chromosomes,    // [pop_size x n], mutable
    brkga3::Fitness*   __restrict__ d_fitness,        // [pop_size], mutable
    const brkga3::GeneIndex* __restrict__ d_fitness_idx, // [pop_size], rank->chrom
    const float*       __restrict__ d_dist,           // [n x n]
    std::uint32_t num_elites,
    std::uint32_t n,
    std::uint32_t max_passes)
{
    const unsigned elite_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (elite_rank >= num_elites) return;

    // Map rank to actual chromosome index
    const unsigned chrom_idx = d_fitness_idx[elite_rank];
    brkga3::GeneIndex* perm = d_perms + chrom_idx * n;

    float current_cost = d_fitness[chrom_idx];
    bool improved = true;

    for (unsigned pass = 0; pass < max_passes && improved; ++pass) {
        improved = false;

        for (unsigned i = 0; i < n - 1; ++i) {
            for (unsigned j = i + 2; j < n; ++j) {
                // Skip if i==0 and j==n-1 (same edge in circular tour)
                if (i == 0 && j == n - 1) continue;

                // Current edges: (perm[i], perm[i+1]) and (perm[j], perm[(j+1)%n])
                // After 2-opt:   (perm[i], perm[j])   and (perm[i+1], perm[(j+1)%n])
                unsigned a = perm[i];
                unsigned b = perm[i + 1];
                unsigned c = perm[j];
                unsigned d = perm[(j + 1) % n];

                float removed = d_dist[a * n + b] + d_dist[c * n + d];
                float added   = d_dist[a * n + c] + d_dist[b * n + d];

                if (added < removed - 1e-6f) {
                    // Apply 2-opt: reverse segment [i+1..j]
                    reverseSegment(perm, i + 1, j);
                    current_cost += (added - removed);
                    improved = true;
                }
            }
        }
    }

    // Update fitness with improved cost
    d_fitness[chrom_idx] = current_cost;

    // Reconstruct random keys so improvement persists through elitism
    brkga3::Gene* chrom = d_chromosomes + chrom_idx * n;
    reconstructKeys(chrom, perm, n);
}


class TspLocalSearch : public brkga3::GpuLocalSearch {
public:
    // Construct with a host-side distance matrix [n x n].
    // max_passes: maximum number of 2-opt improvement passes per chromosome.
    explicit TspLocalSearch(const std::vector<float>& distances, std::uint32_t n,
                            std::uint32_t max_passes = 3)
        : host_dist_(distances), n_(n), max_passes_(max_passes) {}

    void initialize(int gpu_id, std::uint32_t chromosome_length,
                    std::uint32_t population_size) override {
        gpu_id_ = gpu_id;
        brkga3::setDevice(gpu_id);

        BRKGA_CUDA_CHECK(cudaMalloc(&d_dist_, n_ * n_ * sizeof(float)));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_dist_, host_dist_.data(),
                                     n_ * n_ * sizeof(float),
                                     cudaMemcpyHostToDevice));
    }

    void apply(cudaStream_t stream,
               std::uint32_t population_size,
               std::uint32_t chromosome_length,
               std::uint32_t num_elites,
               brkga3::Gene*            d_chromosomes,
               brkga3::Gene*            /*d_genes_soa*/,
               brkga3::GeneIndex*       d_permutations,
               brkga3::Fitness*         d_fitness,
               const brkga3::GeneIndex* d_fitness_idx) override {

        // One thread per elite chromosome
        constexpr unsigned THREADS = 128;
        unsigned blocks = (num_elites + THREADS - 1) / THREADS;

        tsp2optKernel<<<blocks, THREADS, 0, stream>>>(
            d_permutations, d_chromosomes, d_fitness, d_fitness_idx,
            d_dist_, num_elites, chromosome_length, max_passes_);
        BRKGA_CUDA_CHECK_LAST();
    }

    void finalize() override {
        if (d_dist_) {
            brkga3::setDevice(gpu_id_);
            BRKGA_CUDA_CHECK(cudaFree(d_dist_));
            d_dist_ = nullptr;
        }
    }

private:
    const std::vector<float>& host_dist_;
    std::uint32_t n_ = 0;
    std::uint32_t max_passes_ = 3;
    int gpu_id_ = -1;
    float* d_dist_ = nullptr;
};

} // namespace tsp
