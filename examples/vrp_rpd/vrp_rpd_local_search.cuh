#pragma once

#include <brkga3/local_search.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <vector>
#include <cstdint>

namespace vrp_rpd {

// ============================================================================
// VRP-RPD GPU Local Search — CHROMOSOME mode
//
// Applied to elite chromosomes each generation:
//   1. Decode genes → operation order + agent hints (O(n) counting sort)
//   2. Swap pairs of operation priorities (if improves makespan)
//   3. Relocate operations to better positions
//   4. Reconstruct random keys in both AoS and SoA layouts
//   5. Re-evaluate fitness via full multi-pass simulation
//
// One thread per elite chromosome.
// ============================================================================

#define VRPD_LS_MAX_CUSTOMERS 1024
#define VRPD_LS_MAX_OPS (2 * VRPD_LS_MAX_CUSTOMERS)
#define VRPD_LS_MAX_AGENTS 16
#define VRPD_LS_SORT_BUCKETS 256

// Full VRP-RPD fitness evaluation (same logic as decoder)
__device__ float vrpRpdEvaluateFull(
    const int* op_order,
    const float* hint_vals,  // raw hint values per operation
    const float* d_travel,
    const float* d_proc,
    int num_customers,
    int n,
    int num_agents,
    int resources_per_agent)
{
    const int num_ops = 2 * num_customers;

    float agent_time[VRPD_LS_MAX_AGENTS] = {};
    int   agent_loc[VRPD_LS_MAX_AGENTS] = {};
    int   agent_inventory[VRPD_LS_MAX_AGENTS] = {};
    for (int a = 0; a < num_agents; ++a)
        agent_inventory[a] = resources_per_agent;

    float dropoff_time[VRPD_LS_MAX_CUSTOMERS + 1] = {};
    bool  dropped[VRPD_LS_MAX_CUSTOMERS + 1] = {};
    bool  picked_up[VRPD_LS_MAX_CUSTOMERS + 1] = {};
    bool  op_done[VRPD_LS_MAX_OPS] = {};

    for (int i = 0; i <= num_customers; ++i)
        dropoff_time[i] = -1.0f;

    int completed_ops = 0;

    for (int pass = 0; pass < num_ops && completed_ops < num_ops; ++pass) {
        bool made_progress = false;

        for (int i = 0; i < num_ops; ++i) {
            int op_idx = op_order[i];
            if (op_done[op_idx]) continue;

            bool is_dropoff = (op_idx < num_customers);
            int customer = is_dropoff ? (op_idx + 1) : (op_idx - num_customers + 1);

            int hinted_agent = min((int)(hint_vals[op_idx] * num_agents), num_agents - 1);

            bool feasible = false;
            int best_agent = -1;
            float best_time = 1e30f;

            if (is_dropoff) {
                if (!dropped[customer]) {
                    for (int a = 0; a < num_agents; ++a) {
                        int agent = (a == 0) ? hinted_agent : ((a <= hinted_agent) ? a - 1 : a);
                        if (agent_inventory[agent] > 0) {
                            float travel = d_travel[agent_loc[agent] * n + customer];
                            float arrival = agent_time[agent] + travel;
                            if (arrival < best_time) {
                                best_time = arrival;
                                best_agent = agent;
                                feasible = true;
                            }
                        }
                    }
                }
            } else {
                if (dropped[customer] && !picked_up[customer]) {
                    float ready_time = dropoff_time[customer] + d_proc[customer];
                    for (int a = 0; a < num_agents; ++a) {
                        int agent = (a == 0) ? hinted_agent : ((a <= hinted_agent) ? a - 1 : a);
                        if (agent_inventory[agent] < resources_per_agent) {
                            float travel = d_travel[agent_loc[agent] * n + customer];
                            float arrival = agent_time[agent] + travel;
                            if (arrival < ready_time) arrival = ready_time;
                            if (arrival < best_time) {
                                best_time = arrival;
                                best_agent = agent;
                                feasible = true;
                            }
                        }
                    }
                }
            }

            if (feasible && best_agent >= 0) {
                float travel = d_travel[agent_loc[best_agent] * n + customer];
                if (is_dropoff) {
                    agent_time[best_agent] += travel;
                    agent_loc[best_agent] = customer;
                    agent_inventory[best_agent]--;
                    dropoff_time[customer] = agent_time[best_agent];
                    dropped[customer] = true;
                } else {
                    float ready_time = dropoff_time[customer] + d_proc[customer];
                    float arrival = agent_time[best_agent] + travel;
                    if (arrival < ready_time) arrival = ready_time;
                    agent_time[best_agent] = arrival;
                    agent_loc[best_agent] = customer;
                    agent_inventory[best_agent]++;
                    picked_up[customer] = true;
                }
                op_done[op_idx] = true;
                completed_ops++;
                made_progress = true;
            }
        }
        if (!made_progress) break;
    }

    float makespan = 0.0f;
    for (int a = 0; a < num_agents; ++a) {
        if (agent_loc[a] != 0) {
            agent_time[a] += d_travel[agent_loc[a] * n + 0];
        }
        if (agent_time[a] > makespan) makespan = agent_time[a];
    }

    int unserviced = 0;
    for (int c = 1; c <= num_customers; ++c) {
        if (!dropped[c]) unserviced++;
        if (!picked_up[c]) unserviced++;
    }

    return makespan + unserviced * 100000.0f;
}


__global__ void vrpRpdLocalSearchKernel(
    brkga3::Gene*            __restrict__ d_chromosomes,
    brkga3::Gene*            __restrict__ d_genes_soa,
    brkga3::Fitness*         __restrict__ d_fitness,
    const brkga3::GeneIndex* __restrict__ d_fitness_idx,
    const float*             __restrict__ d_travel,
    const float*             __restrict__ d_proc,
    std::uint32_t num_elites,
    std::uint32_t num_customers,
    std::uint32_t n,
    std::uint32_t chrom_len,
    std::uint32_t pop_size,
    int num_agents,
    int resources_per_agent,
    std::uint32_t max_passes)
{
    const unsigned elite_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (elite_rank >= num_elites) return;
    if (num_customers > VRPD_LS_MAX_CUSTOMERS) return;

    const unsigned chrom_idx = d_fitness_idx[elite_rank];
    const int num_ops = 2 * (int)num_customers;

    // Decode operation order from SoA
    int op_order[VRPD_LS_MAX_OPS] = {};
    float hint_vals[VRPD_LS_MAX_OPS] = {};

    // Insertion sort for operation priorities (component 0)
    // Correct for any n (no bucket collisions unlike counting sort)
    {
        float keys[VRPD_LS_MAX_OPS];
        for (int i = 0; i < num_ops; ++i) {
            keys[i] = d_genes_soa[i * pop_size + chrom_idx];
            op_order[i] = i;
        }
        for (int i = 1; i < num_ops; ++i) {
            float kv = keys[i];
            int iv = op_order[i];
            int j = i - 1;
            while (j >= 0 && keys[j] > kv) {
                keys[j + 1] = keys[j];
                op_order[j + 1] = op_order[j];
                j--;
            }
            keys[j + 1] = kv;
            op_order[j + 1] = iv;
        }
    }

    // Read agent hints (component 1)
    for (int i = 0; i < num_ops; ++i) {
        hint_vals[i] = d_genes_soa[(num_ops + i) * pop_size + chrom_idx];
    }

    float current_cost = d_fitness[chrom_idx];
    bool improved_any = false;

    // --- Focused local search: bottleneck swaps + priority shifts ---
    // Much faster than full O(n²): only O(passes * n) evaluations
    for (unsigned pass = 0; pass < max_passes; ++pass) {
        bool improved = false;

        // Step 1: Find bottleneck — which operation position causes Cmax?
        // Evaluate once to find agent times, then identify the bottleneck op.
        // We do this by removing each op near the end of the priority and
        // seeing which swap reduces Cmax.

        // Step 2: Try swapping each position with the bottleneck region.
        // Find the last few operations in the priority order (positions
        // num_ops-1, num_ops-2, ...) — these are the most likely bottleneck
        // contributors since they execute last.
        // Try swapping them with earlier positions.
        int window = min(num_ops, 3);  // check last 3 ops (bottleneck region)
        for (int tail = num_ops - 1; tail >= num_ops - window && tail >= 0; --tail) {
            for (int head = 0; head < num_ops - window; ++head) {
                // Swap
                int tmp = op_order[head];
                op_order[head] = op_order[tail];
                op_order[tail] = tmp;

                float new_cost = vrpRpdEvaluateFull(
                    op_order, hint_vals, d_travel, d_proc,
                    num_customers, n, num_agents, resources_per_agent);

                if (new_cost < current_cost - 1e-4f) {
                    current_cost = new_cost;
                    improved = true;
                    improved_any = true;
                } else {
                    op_order[tail] = op_order[head];
                    op_order[head] = tmp;
                }
            }
        }

        // Step 3: Agent hint perturbation — for the last few ops,
        // try each possible agent assignment
        for (int tail = num_ops - 1; tail >= num_ops - window && tail >= 0; --tail) {
            int op_idx = op_order[tail];
            float orig_hint = hint_vals[op_idx];
            for (int a = 0; a < num_agents; ++a) {
                float new_hint = (a + 0.5f) / (float)num_agents;
                if (fabsf(new_hint - orig_hint) < 0.01f) continue;
                hint_vals[op_idx] = new_hint;

                float new_cost = vrpRpdEvaluateFull(
                    op_order, hint_vals, d_travel, d_proc,
                    num_customers, n, num_agents, resources_per_agent);

                if (new_cost < current_cost - 1e-4f) {
                    current_cost = new_cost;
                    improved = true;
                    improved_any = true;
                } else {
                    hint_vals[op_idx] = orig_hint;
                }
            }
        }

        if (!improved) break;
    }

    if (improved_any) {
        d_fitness[chrom_idx] = current_cost;

        // Reconstruct operation priority keys (component 0)
        float inv_n = 1.0f / (float)num_ops;
        for (int rank = 0; rank < num_ops; ++rank) {
            float key = (rank + 0.5f) * inv_n;
            unsigned gene_idx = op_order[rank];
            d_chromosomes[chrom_idx * chrom_len + gene_idx] = key;
            d_genes_soa[gene_idx * pop_size + chrom_idx] = key;
        }

        // Write back agent hints (component 1)
        for (int i = 0; i < num_ops; ++i) {
            d_chromosomes[chrom_idx * chrom_len + num_ops + i] = hint_vals[i];
            d_genes_soa[(num_ops + i) * pop_size + chrom_idx] = hint_vals[i];
        }
    }
}


class VrpRpdLocalSearch : public brkga3::GpuLocalSearch {
public:
    VrpRpdLocalSearch(const std::vector<float>& travel,
                      const std::vector<float>& proc_times,
                      std::uint32_t n,
                      int num_agents,
                      int resources_per_agent,
                      std::uint32_t max_passes = 1)
        : host_travel_(travel), host_proc_(proc_times),
          n_(n), num_customers_(n - 1),
          num_agents_(num_agents), resources_per_agent_(resources_per_agent),
          max_passes_(max_passes) {}

    void initialize(int gpu_id, std::uint32_t chromosome_length,
                    std::uint32_t population_size) override {
        gpu_id_ = gpu_id;
        brkga3::setDevice(gpu_id);

        size_t mat_bytes = n_ * n_ * sizeof(float);
        BRKGA_CUDA_CHECK(cudaMalloc(&d_travel_, mat_bytes));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_travel_, host_travel_.data(), mat_bytes,
                                     cudaMemcpyHostToDevice));

        size_t proc_bytes = n_ * sizeof(float);
        BRKGA_CUDA_CHECK(cudaMalloc(&d_proc_, proc_bytes));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_proc_, host_proc_.data(), proc_bytes,
                                     cudaMemcpyHostToDevice));
    }

    void apply(cudaStream_t stream,
               std::uint32_t population_size,
               std::uint32_t chromosome_length,
               std::uint32_t num_elites,
               brkga3::Gene*            d_chromosomes,
               brkga3::Gene*            d_genes_soa,
               brkga3::GeneIndex*       /*d_permutations*/,
               brkga3::Fitness*         d_fitness,
               const brkga3::GeneIndex* d_fitness_idx) override {
        constexpr unsigned THREADS = 32;  // heavy per-thread work
        unsigned blocks = (num_elites + THREADS - 1) / THREADS;

        vrpRpdLocalSearchKernel<<<blocks, THREADS, 0, stream>>>(
            d_chromosomes, d_genes_soa, d_fitness, d_fitness_idx,
            d_travel_, d_proc_,
            num_elites, num_customers_, n_,
            chromosome_length, population_size,
            num_agents_, resources_per_agent_, max_passes_);
        BRKGA_CUDA_CHECK_LAST();
    }

    void finalize() override {
        brkga3::setDevice(gpu_id_);
        if (d_travel_) { BRKGA_CUDA_CHECK(cudaFree(d_travel_)); d_travel_ = nullptr; }
        if (d_proc_)   { BRKGA_CUDA_CHECK(cudaFree(d_proc_));   d_proc_   = nullptr; }
    }

private:
    const std::vector<float>& host_travel_;
    const std::vector<float>& host_proc_;
    std::uint32_t n_;
    std::uint32_t num_customers_;
    int num_agents_;
    int resources_per_agent_;
    std::uint32_t max_passes_;
    int gpu_id_ = -1;
    float* d_travel_ = nullptr;
    float* d_proc_   = nullptr;
};

} // namespace vrp_rpd
