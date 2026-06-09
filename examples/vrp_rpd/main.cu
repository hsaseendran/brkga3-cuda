#include <brkga3/brkga.cuh>
#include <brkga3/config.hpp>
#include <brkga3/types.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include "vrp_rpd_decoder.cuh"
#include "vrp_rpd_instance.hpp"
#include "vrp_rpd_local_search.cuh"
#include "vrp_rpd_decoder_twophase.cuh"

// ALNS integration
#include <alns/gpu/multi_gpu.hpp>

// Provided on the include path by CMake (third_party/alns/examples/vrp_rpd)
#include "vrp_rpd_config.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <memory>
#include <vector>
#include <algorithm>
#include <numeric>

// ============================================================================
// GPU kernel: Convert one ALNS Solution → BRKGA chromosome (AoS layout)
//
// One thread = one solution. Reads directly from ALNS device memory.
// Output: d_chromosomes[sol_i * chrom_len + gene_j]
// ============================================================================

#define ALNS_MAX_OPS (2 * VRPRPDConfig::MAX_CUSTOMERS)

__global__ void extractObjectivesKernel(
    const VRPRPDConfig::Solution* __restrict__ d_solutions,
    float* __restrict__ d_objectives,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) d_objectives[i] = d_solutions[i].objective;
}

__global__ void alnsToChromosomeKernel(
    const VRPRPDConfig::Solution* __restrict__ d_solutions,
    brkga3::Gene*                 __restrict__ d_chromosomes,
    int num_solutions,
    int num_customers,
    int num_agents)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_solutions) return;

    const auto& sol = d_solutions[idx];
    const int num_ops = 2 * num_customers;
    const int chrom_len = 4 * num_customers;
    brkga3::Gene* out = d_chromosomes + idx * chrom_len;

    // Initialize all genes to 0.5
    for (int i = 0; i < chrom_len; ++i) out[i] = 0.5f;

    // Collect (op_idx, scheduled_time, agent) from routes
    int op_indices[ALNS_MAX_OPS];
    float op_times[ALNS_MAX_OPS];
    int op_agents[ALNS_MAX_OPS];
    int count = 0;

    for (int agent = 0; agent < num_agents && agent < VRPRPDConfig::MAX_AGENTS; ++agent) {
        int route_len = sol.route_lengths[agent];
        for (int i = 0; i < route_len; ++i) {
            OperationID op_id = sol.route_ops[agent][i];
            int c = vrp_getCustomer(op_id);
            int type = vrp_getOpType(op_id);
            if (c < 0 || c >= num_customers) continue;

            op_indices[count] = (type == OP_PICK_UP) ? (num_customers + c) : c;
            op_times[count] = (type == OP_DROP_OFF) ? sol.dropoff_time[c] : sol.pickup_actual_time[c];
            op_agents[count] = agent;
            count++;
        }
    }

    // Insertion sort by scheduled_time (matches decoder exactly)
    for (int i = 1; i < count; ++i) {
        float key = op_times[i];
        int idx_v = op_indices[i];
        int agt_v = op_agents[i];
        int j = i - 1;
        while (j >= 0 && op_times[j] > key) {
            op_times[j+1] = op_times[j];
            op_indices[j+1] = op_indices[j];
            op_agents[j+1] = op_agents[j];
            --j;
        }
        op_times[j+1] = key;
        op_indices[j+1] = idx_v;
        op_agents[j+1] = agt_v;
    }

    // Assign priority + agent-hint genes
    float inv_n = 1.0f / static_cast<float>(count > 0 ? count : 1);
    for (int r = 0; r < count; ++r) {
        int op_idx = op_indices[r];
        out[op_idx] = (r + 0.5f) * inv_n;
        out[num_ops + op_idx] = (op_agents[r] + 0.5f) / static_cast<float>(num_agents);
    }
}


struct Args {
    std::string tt_file;
    std::string proc_file;
    int num_agents          = 3;
    int resources_per_agent = 2;
    int num_gpus            = 8;
    int num_pops            = 3;
    int pop_size            = 1024;
    int generations         = 5000;
    int seed                = 42;
    int alns_time           = 30;
    int alns_solutions      = 0;
    bool two_phase          = false;  // ablation: two-phase decoder
};

static Args parseArgs(int argc, char** argv) {
    Args a;
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage: %s <tt_csv> <proc_csv> [agents] [resources] "
            "[num_gpus] [num_pops] [pop_size] [gens] [seed] "
            "[--alns-time N] [--alns-solutions N]\n", argv[0]);
        std::exit(1);
    }
    a.tt_file   = argv[1];
    a.proc_file = argv[2];

    std::vector<std::string> positional;
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--alns-time" && i + 1 < argc) {
            a.alns_time = std::atoi(argv[++i]);
        } else if (arg == "--alns-solutions" && i + 1 < argc) {
            a.alns_solutions = std::atoi(argv[++i]);
        } else if (arg == "--no-alns") {
            a.alns_time = 0;
        } else if (arg == "--two-phase") {
            a.two_phase = true;
        } else if (arg[0] != '-') {
            positional.push_back(arg);
        }
    }

    if (positional.size() > 0) a.num_agents          = std::atoi(positional[0].c_str());
    if (positional.size() > 1) a.resources_per_agent = std::atoi(positional[1].c_str());
    if (positional.size() > 2) a.num_gpus            = std::atoi(positional[2].c_str());
    if (positional.size() > 3) a.num_pops            = std::atoi(positional[3].c_str());
    if (positional.size() > 4) a.pop_size            = std::atoi(positional[4].c_str());
    if (positional.size() > 5) a.generations         = std::atoi(positional[5].c_str());
    if (positional.size() > 6) a.seed                = std::atoi(positional[6].c_str());

    return a;
}

int main(int argc, char** argv) {
    auto args = parseArgs(argc, argv);

    std::printf("Loading VRP-RPD instance:\n");
    std::printf("  TT:   %s\n", args.tt_file.c_str());
    std::printf("  Proc: %s\n", args.proc_file.c_str());

    std::string name = args.tt_file;
    auto pos = name.find_last_of('/');
    if (pos != std::string::npos) name = name.substr(pos + 1);
    pos = name.find("_TSPJ_TT");
    if (pos != std::string::npos) name = name.substr(0, pos);
    pos = name.find("_matrix");
    if (pos != std::string::npos) name = name.substr(0, pos);

    auto instance = vrp_rpd::loadVRPRPD(
        args.tt_file, args.proc_file,
        args.num_agents, args.resources_per_agent, name);

    std::uint32_t chrom_len = 4 * instance.num_customers;

    // ====================================================================
    // Phase 1: ALNS — find best solution (single best, no history pool)
    // ====================================================================
    double alns_time_s = 0.0;
    float alns_best_obj = 0.0f;
    brkga3::Gene* d_warm_chromosome = nullptr;  // single chromosome on GPU 0

    if (args.alns_time > 0) {
        // Reduce blocks for large instances to avoid GPU OOM from local memory
        // (each block uses ~10MB local mem with prefix caches)
        int default_spg = (instance.num_customers > 200) ? 32 : 128;
        int solutions_per_gpu = (args.alns_solutions > 0)
            ? (args.alns_solutions + args.num_gpus - 1) / args.num_gpus
            : default_spg;

        alns::ALNSRuntimeConfig alns_cfg;
        alns_cfg.max_iterations = 10000000;  // let time limit control stopping
        alns_cfg.max_time_seconds = args.alns_time;
        alns_cfg.cooling_rate = 0.99975f;
        alns_cfg.initial_temp_factor = 0.30f;
        // Scale removal fraction down for large instances to keep repair tractable.
        // Repair is O(removed² × route_len²) — for N>200 we cap removed count.
        float removal_frac = 0.05f;
        if (instance.num_customers > 200) {
            // Cap at ~10 removed customers for large instances
            removal_frac = fminf(0.05f, 10.0f / instance.num_customers);
        }
        alns_cfg.max_removal_fraction = removal_frac;
        alns_cfg.min_removal = (instance.num_customers > 200) ? 3 : 4;
        alns_cfg.stagnation_threshold = 2000;
        alns_cfg.reheat_factor = 0.5f;
        alns_cfg.num_gpus = args.num_gpus;
        alns_cfg.solutions_per_gpu = solutions_per_gpu;
        alns_cfg.history_slots_per_block = 0;  // no history — just d_best
        alns_cfg.history_warmup_fraction = 0.0f;
        // For large instances, reduce iterations per kernel launch so time limit can kick in
        if (instance.num_customers > 200)
            alns_cfg.iterations_per_launch = 1;
        alns_cfg.verbose = true;

        std::printf("\n=== Phase 1: ALNS ===\n");
        std::printf("  GPUs:            %d\n", args.num_gpus);
        std::printf("  Solutions/GPU:   %d\n", solutions_per_gpu);
        std::printf("  Time limit:      %ds\n", args.alns_time);

        VRPRPDConfig::ProblemData alns_data;
        alns_data.num_customers = instance.num_customers;
        alns_data.num_agents = args.num_agents;
        alns_data.resources_per_agent = args.resources_per_agent;
        alns_data.num_locations = instance.n;
        alns_data.travel_pitch = instance.n;
        alns_data.travel_times = new float[instance.n * instance.n];
        alns_data.processing_times = new float[instance.num_customers];

        for (size_t i = 0; i < instance.travel.size(); ++i)
            alns_data.travel_times[i] = instance.travel[i];
        for (std::uint32_t i = 0; i < instance.num_customers; ++i)
            alns_data.processing_times[i] = instance.proc_times[i + 1];

        float max_tt = 0;
        for (size_t i = 0; i < instance.travel.size(); ++i)
            max_tt = std::max(max_tt, instance.travel[i]);
        alns_data.max_travel_time = max_tt;

        auto t_alns_start = std::chrono::high_resolution_clock::now();

        alns::MultiGPUSolver<VRPRPDConfig> solver(alns_cfg);
        auto dev_pool = solver.solvePoolDevice(alns_data);

        auto t_alns_end = std::chrono::high_resolution_clock::now();
        alns_time_s = std::chrono::duration<double>(t_alns_end - t_alns_start).count();

        // Sync all GPUs to clear any pending ALNS errors before extraction
        for (auto& pg : dev_pool.gpus) {
            cudaSetDevice(pg.gpu_id);
            auto err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                std::printf("  GPU %d post-ALNS error: %s — resetting\n",
                    pg.gpu_id, cudaGetErrorString(err));
                cudaDeviceReset();
            }
        }

        // Find best among all d_best blocks across GPUs.
        // Copy objectives to host (one float per block).
        int total_best = dev_pool.total_best;
        std::vector<float> h_best_objs(total_best);
        int off = 0;
        for (auto& pg : dev_pool.gpus) {
            cudaSetDevice(pg.gpu_id);
            float* d_objs = nullptr;
            auto merr = cudaMalloc(&d_objs, pg.num_blocks * sizeof(float));
            if (merr != cudaSuccess) {
                std::printf("  GPU %d malloc failed: %s\n", pg.gpu_id, cudaGetErrorString(merr));
                for (int i = 0; i < pg.num_blocks; i++) h_best_objs[off + i] = 1e30f;
                off += pg.num_blocks;
                continue;
            }
            {
                int t = 256, b = (pg.num_blocks + t - 1) / t;
                extractObjectivesKernel<<<b, t>>>(pg.d_best, d_objs, pg.num_blocks);
                BRKGA_CUDA_CHECK(cudaGetLastError());
            }
            BRKGA_CUDA_CHECK(cudaMemcpy(h_best_objs.data() + off, d_objs,
                pg.num_blocks * sizeof(float), cudaMemcpyDeviceToHost));
            BRKGA_CUDA_CHECK(cudaFree(d_objs));
            off += pg.num_blocks;
        }

        // Find the single best
        int best_idx = -1;
        float best_val = 1e30f;
        for (int i = 0; i < total_best; ++i) {
            if (h_best_objs[i] > 0 && h_best_objs[i] < best_val) {
                best_val = h_best_objs[i];
                best_idx = i;
            }
        }

        if (best_idx >= 0) {
            alns_best_obj = best_val;
            std::printf("  ALNS completed in %.1fs\n", alns_time_s);
            std::printf("  Best ALNS makespan: %.2f\n", alns_best_obj);

            // Figure out which GPU and block the best solution is on
            int src_gpu = 0, local_idx = best_idx;
            for (auto& pg : dev_pool.gpus) {
                if (local_idx < pg.num_blocks) {
                    src_gpu = pg.gpu_id;
                    break;
                }
                local_idx -= pg.num_blocks;
            }

            // Convert that single solution to a chromosome on GPU
            cudaSetDevice(src_gpu);
            BRKGA_CUDA_CHECK(cudaMalloc(&d_warm_chromosome, chrom_len * sizeof(brkga3::Gene)));
            alnsToChromosomeKernel<<<1, 1>>>(
                dev_pool.gpus[src_gpu].d_best + local_idx,
                d_warm_chromosome,
                1, instance.num_customers, args.num_agents);
            BRKGA_CUDA_CHECK(cudaGetLastError());
            BRKGA_CUDA_CHECK(cudaDeviceSynchronize());

            // If not on GPU 0, move the chromosome there for injection
            if (src_gpu != 0) {
                brkga3::Gene* d_tmp = nullptr;
                cudaSetDevice(0);
                BRKGA_CUDA_CHECK(cudaMalloc(&d_tmp, chrom_len * sizeof(brkga3::Gene)));
                BRKGA_CUDA_CHECK(cudaMemcpy(d_tmp, d_warm_chromosome,
                    chrom_len * sizeof(brkga3::Gene), cudaMemcpyDeviceToDevice));
                cudaSetDevice(src_gpu);
                BRKGA_CUDA_CHECK(cudaFree(d_warm_chromosome));
                d_warm_chromosome = d_tmp;
            }
        } else {
            std::printf("  ALNS: no valid solution found\n");
        }

        delete[] alns_data.travel_times;
        delete[] alns_data.processing_times;
    }

    // ====================================================================
    // Phase 2: BRKGA evolution with ALNS-seeded best
    // ====================================================================
    std::printf("\n=== Phase 2: BRKGA Evolution ===\n");

    auto cfg = brkga3::BrkgaConfig::Builder()
        .chromosomeLength(chrom_len)
        .decodeMode(brkga3::DecodeMode::CHROMOSOME)
        .permutationComponentSize(2 * instance.num_customers, 1)  // sort ops only, not hints
        .optimizationSense(brkga3::OptimizationSense::MINIMIZE)
        .populationSize(args.pop_size)
        .numElites(25)
        .numMutants(25)
        .numParents(2, brkga3::BiasType::LINEAR, 1)
        .numGpus(args.num_gpus)
        .numPopulations(args.num_pops)
        .migrationInterval(50)
        .numElitesToMigrate(2)
        .threadsPerBlock(128)
        .seed(args.seed)
        .build();

    cfg.bias_cdf = {0.75f, 1.0f};

    std::printf("  Instance:    %s\n", instance.name.c_str());
    std::printf("  Customers:   %u\n", instance.num_customers);
    std::printf("  Agents:      %d (resources: %d)\n", args.num_agents, args.resources_per_agent);
    std::printf("  Chrom len:   %u (4 x %u)\n", chrom_len, instance.num_customers);
    std::printf("  GPUs:        %u\n", cfg.num_gpus);
    std::printf("  Pops/GPU:    %u\n", cfg.num_populations);
    std::printf("  Pop size:    %u\n", cfg.population_size);
    std::printf("  Generations: %d\n", args.generations);
    std::printf("  Seed:        %d\n", args.seed);

    auto decoder_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuDecoder> {
        if (args.two_phase) {
            std::printf("  Decoder: TWO-PHASE (ablation)\n");
            return std::make_unique<vrp_rpd::VrpRpdTwoPhaseDecoder>(
                instance.travel, instance.proc_times, instance.n,
                args.num_agents, args.resources_per_agent);
        }
        return std::make_unique<vrp_rpd::VrpRpdDecoder>(
            instance.travel, instance.proc_times, instance.n,
            args.num_agents, args.resources_per_agent);
    };

    auto ls_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuLocalSearch> {
        return std::make_unique<vrp_rpd::VrpRpdLocalSearch>(
            instance.travel, instance.proc_times, instance.n,
            args.num_agents, args.resources_per_agent, /*max_passes=*/1);
    };

    cfg.local_search_interval = 1000;  // apply LS every 1000 generations

    cfg.local_search_interval = 200;

    std::printf("\nInitializing BRKGA...\n");
    std::printf("  Local search: bottleneck-swap (every %u gens)\n", cfg.local_search_interval);
    brkga3::Brkga brkga(cfg, decoder_factory, ls_factory);

    // Inject the single best ALNS chromosome into slot 0 of all populations
    if (d_warm_chromosome) {
        brkga.injectChromosomesDevice(d_warm_chromosome, 1, 0);
        cudaSetDevice(0);
        BRKGA_CUDA_CHECK(cudaFree(d_warm_chromosome));
        d_warm_chromosome = nullptr;

        auto init_best = brkga.getBestFitness();
        std::printf("  ALNS best objective:            %.2f\n", alns_best_obj);
        std::printf("  BRKGA GPU best after injection: %.2f\n", init_best);

        float rel_err = std::abs(init_best - alns_best_obj) / std::max(alns_best_obj, 1e-9f);
        if (rel_err < 0.001f) {
            std::printf("  Warm-start fidelity: PASS (err=%.4f%%)\n", rel_err * 100.0f);
        } else {
            std::printf("  Warm-start fidelity: MISMATCH (err=%.4f%%, ALNS=%.2f, GPU=%.2f)\n",
                        rel_err * 100.0f, alns_best_obj, init_best);
        }
    }

    std::printf("\nStarting evolution...\n");
    auto t_start = std::chrono::high_resolution_clock::now();

    for (int g = 1; g <= args.generations; ++g) {
        brkga.evolve();

        if (g % 100 == 0 || g == 1 || g == args.generations) {
            auto best = brkga.getBestFitness();
            auto t_now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(t_now - t_start).count();
            std::printf("  Gen %5d | Best: %12.2f | Time: %.3fs\n",
                        g, best, elapsed);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double evo_s = std::chrono::duration<double>(t_end - t_start).count();

    auto best_fitness = brkga.getBestFitness();

    std::printf("\n--- Results ---\n");
    std::printf("Instance:     %s\n", instance.name.c_str());
    std::printf("Agents:       %d (resources: %d)\n", args.num_agents, args.resources_per_agent);
    std::printf("Best fitness: %.2f\n", best_fitness);
    std::printf("ALNS time:    %.3f s\n", alns_time_s);
    std::printf("BRKGA time:   %.3f s\n", evo_s);
    std::printf("Total time:   %.3f s\n", alns_time_s + evo_s);
    std::printf("Time/gen:     %.3f ms\n", evo_s / args.generations * 1000.0);
    std::printf("Seed:         %d\n", args.seed);

    return 0;
}
