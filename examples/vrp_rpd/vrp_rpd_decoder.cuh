#pragma once

#include <brkga3/decoder.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <vector>
#include <cstdint>

namespace vrp_rpd {

// ============================================================================
// VRP-RPD GPU Decoder — CHROMOSOME mode with insertion sort
//
// Resource-Constrained Multi-Agent Drop-and-Pick Problem
// Supports interleaved operations and cross-agent pickups.
//
// Chromosome: 4 * num_customers genes
//   Component 0 [0 .. 2N-1]:    operation priorities (N dropoffs + N pickups)
//   Component 1 [2N .. 4N-1]:   agent hints (N dropoffs + N pickups)
//
// Operations: indices 0..N-1 are dropoffs, N..2N-1 are pickups.
// Multi-pass simulation guarantees feasibility.
// ============================================================================

#define VRPD_MAX_CUSTOMERS 1024
#define VRPD_MAX_AGENTS 16
#define VRPD_MAX_OPS (2 * VRPD_MAX_CUSTOMERS)

__global__ void vrpRpdDecodeKernel(
    const brkga3::Gene*      __restrict__ d_genes_soa,
    const brkga3::GeneIndex* __restrict__ d_permutations,
    brkga3::Fitness*         __restrict__ d_fitness,
    const float*             __restrict__ d_travel,
    const float*             __restrict__ d_proc,
    std::uint32_t pop_size,
    std::uint32_t chrom_len,
    std::uint32_t num_customers,
    std::uint32_t n,                // matrix dim = num_customers + 1
    int num_agents,
    int resources_per_agent,
    float penalty_weight)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;
    if (num_customers > VRPD_MAX_CUSTOMERS) {
        d_fitness[idx] = 1e30f;
        return;
    }

    const int num_ops = 2 * (int)num_customers;

    // Read operation order from framework's segmented sort (via d_permutations)
    // d_permutations is allocated with chrom_len elements per chromosome.
    // Only the first 2N slots are filled (1 component of size 2N).
    int op_order[VRPD_MAX_OPS];
    for (int i = 0; i < num_ops; ++i) {
        op_order[i] = d_permutations[idx * chrom_len + i];
    }

    // Agent state
    float agent_time[VRPD_MAX_AGENTS];
    int   agent_loc[VRPD_MAX_AGENTS];
    int   agent_inventory[VRPD_MAX_AGENTS];

    for (int a = 0; a < num_agents; ++a) {
        agent_time[a] = 0.0f;
        agent_loc[a] = 0;
        agent_inventory[a] = resources_per_agent;
    }

    // Customer state
    float dropoff_time[VRPD_MAX_CUSTOMERS + 1];
    bool  dropped[VRPD_MAX_CUSTOMERS + 1];
    bool  picked_up[VRPD_MAX_CUSTOMERS + 1];

    for (int i = 0; i <= (int)num_customers; ++i) {
        dropoff_time[i] = -1.0f;
        dropped[i] = false;
        picked_up[i] = false;
    }

    bool op_done[VRPD_MAX_OPS];
    for (int i = 0; i < num_ops; ++i) op_done[i] = false;

    float total_travel = 0.0f;
    int completed_ops = 0;

    // Multi-pass simulation
    for (int pass = 0; pass < num_ops && completed_ops < num_ops; ++pass) {
        bool made_progress = false;

        for (int i = 0; i < num_ops; ++i) {
            int op_idx = op_order[i];
            if (op_done[op_idx]) continue;

            bool is_dropoff = (op_idx < (int)num_customers);
            int customer = is_dropoff ? (op_idx + 1) : (op_idx - (int)num_customers + 1);

            // Read agent hint from component 1
            float hint_val = d_genes_soa[(num_ops + op_idx) * pop_size + idx];
            int hinted_agent = min((int)(hint_val * num_agents), num_agents - 1);

            bool feasible = false;
            int best_agent = -1;
            float best_time = 1e30f;

            if (is_dropoff) {
                if (!dropped[customer]) {
                    // Hint-first: use hinted agent if feasible, else find earliest
                    if (agent_inventory[hinted_agent] > 0) {
                        float travel = d_travel[agent_loc[hinted_agent] * n + customer];
                        best_time = agent_time[hinted_agent] + travel;
                        best_agent = hinted_agent;
                        feasible = true;
                    } else {
                        for (int a = 0; a < num_agents; ++a) {
                            if (agent_inventory[a] > 0) {
                                float travel = d_travel[agent_loc[a] * n + customer];
                                float arrival = agent_time[a] + travel;
                                if (arrival < best_time) {
                                    best_time = arrival;
                                    best_agent = a;
                                    feasible = true;
                                }
                            }
                        }
                    }
                }
            } else {
                if (dropped[customer] && !picked_up[customer]) {
                    float ready_time = dropoff_time[customer] + d_proc[customer];
                    if (agent_inventory[hinted_agent] < resources_per_agent) {
                        float travel = d_travel[agent_loc[hinted_agent] * n + customer];
                        float arrival = agent_time[hinted_agent] + travel;
                        if (arrival < ready_time) arrival = ready_time;
                        best_time = arrival;
                        best_agent = hinted_agent;
                        feasible = true;
                    } else {
                        for (int a = 0; a < num_agents; ++a) {
                            if (agent_inventory[a] < resources_per_agent) {
                                float travel = d_travel[agent_loc[a] * n + customer];
                                float arrival = agent_time[a] + travel;
                                if (arrival < ready_time) arrival = ready_time;
                                if (arrival < best_time) {
                                    best_time = arrival;
                                    best_agent = a;
                                    feasible = true;
                                }
                            }
                        }
                    }
                }
            }

            if (feasible && best_agent >= 0) {
                float travel = d_travel[agent_loc[best_agent] * n + customer];
                total_travel += travel;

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

    // Return to depot
    float makespan = 0.0f;
    for (int a = 0; a < num_agents; ++a) {
        if (agent_loc[a] != 0) {
            float ret = d_travel[agent_loc[a] * n + 0];
            total_travel += ret;
            agent_time[a] += ret;
        }
        if (agent_time[a] > makespan) makespan = agent_time[a];
    }

    // Penalty for unserviced
    int unserviced = 0;
    for (int c = 1; c <= (int)num_customers; ++c) {
        if (!dropped[c]) unserviced++;
        if (!picked_up[c]) unserviced++;
    }

    d_fitness[idx] = makespan + unserviced * penalty_weight;
}


class VrpRpdDecoder : public brkga3::GpuDecoder {
public:
    VrpRpdDecoder(const std::vector<float>& travel,
                  const std::vector<float>& proc_times,
                  std::uint32_t n,
                  int num_agents,
                  int resources_per_agent)
        : host_travel_(travel), host_proc_(proc_times),
          n_(n), num_customers_(n - 1),
          num_agents_(num_agents), resources_per_agent_(resources_per_agent) {}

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

    void decode(cudaStream_t stream,
                std::uint32_t population_size,
                std::uint32_t chromosome_length,
                const brkga3::Gene*      d_genes_soa,
                const brkga3::GeneIndex* d_permutations,
                brkga3::Fitness*         d_fitness) override {
        constexpr unsigned THREADS = 128;
        unsigned blocks = (population_size + THREADS - 1) / THREADS;

        float penalty = 100000.0f;

        vrpRpdDecodeKernel<<<blocks, THREADS, 0, stream>>>(
            d_genes_soa, d_permutations, d_fitness, d_travel_, d_proc_,
            population_size, chromosome_length, num_customers_, n_,
            num_agents_, resources_per_agent_, penalty);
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
    int gpu_id_ = -1;
    float* d_travel_ = nullptr;
    float* d_proc_   = nullptr;
};

} // namespace vrp_rpd
