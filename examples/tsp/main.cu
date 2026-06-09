#include <brkga3/brkga.cuh>
#include <brkga3/config.hpp>
#include <brkga3/types.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include "tsp_decoder.cuh"
#include "tsp_local_search.cuh"
#include "tsp_instance.hpp"
#include "../common/json_reader.hpp"

// ALNS integration
#include <alns/gpu/multi_gpu.hpp>
#include "tsp_config.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <memory>
#include <vector>

// Convert an ALNS tour (ordered city indices) to BRKGA random-key chromosome.
// gene[tour[rank]] = (rank + 0.5) / n ensures sorting genes reproduces the tour.
static std::vector<brkga3::Gene> tourToChromosome(const std::vector<int>& tour,
                                                   std::uint32_t n) {
    std::vector<brkga3::Gene> genes(n);
    float inv_n = 1.0f / static_cast<float>(n);
    for (std::uint32_t rank = 0; rank < n; ++rank) {
        genes[tour[rank]] = (rank + 0.5f) * inv_n;
    }
    return genes;
}

// Parse CLI args: positional + optional --warm-start <file>
struct Args {
    std::string tsp_file;
    int num_gpus    = 1;
    int num_pops    = 1;
    int pop_size    = 512;
    int generations = 1000;
    int seed        = 42;
    std::string warm_start_file;
    bool local_search = false;
    int alns_time   = 0;     // ALNS time limit in seconds (0 = disabled)
    int migration_interval = 50;  // Migration every N generations
};

static Args parseArgs(int argc, char** argv) {
    Args a;
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <tsp_file> [num_gpus] [num_pops] [pop_size] [gens] [seed] "
            "[--warm-start <json>] [--local-search]\n", argv[0]);
        std::exit(1);
    }

    a.tsp_file = argv[1];

    // Collect positional args (skip --flags)
    std::vector<std::string> positional;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--warm-start" && i + 1 < argc) {
            a.warm_start_file = argv[++i];
        } else if (arg == "--local-search") {
            a.local_search = true;
        } else if (arg == "--alns-time" && i + 1 < argc) {
            a.alns_time = std::atoi(argv[++i]);
        } else if (arg == "--migration-interval" && i + 1 < argc) {
            a.migration_interval = std::atoi(argv[++i]);
        } else if (arg[0] != '-') {
            positional.push_back(arg);
        }
    }

    if (positional.size() > 0) a.num_gpus    = std::atoi(positional[0].c_str());
    if (positional.size() > 1) a.num_pops    = std::atoi(positional[1].c_str());
    if (positional.size() > 2) a.pop_size    = std::atoi(positional[2].c_str());
    if (positional.size() > 3) a.generations = std::atoi(positional[3].c_str());
    if (positional.size() > 4) a.seed        = std::atoi(positional[4].c_str());

    return a;
}

int main(int argc, char** argv) {
    auto args = parseArgs(argc, argv);

    // --- Load TSP instance ---
    std::printf("Loading TSP instance: %s\n", args.tsp_file.c_str());
    auto instance = tsp::loadTSPLIB(args.tsp_file);
    std::printf("  Name: %s\n", instance.name.c_str());
    std::printf("  Cities: %u\n", instance.n);

    // --- Phase 1: ALNS warm-start ---
    double alns_time_s = 0.0;
    float alns_best_obj = 0.0f;
    std::vector<brkga3::Gene> warm_chromosome;

    if (args.alns_time > 0) {
        int solutions_per_gpu = 128;
        alns::ALNSRuntimeConfig alns_cfg;
        alns_cfg.max_iterations = 1000000000;  // 1B — let time limit control
        alns_cfg.max_time_seconds = args.alns_time;
        alns_cfg.cooling_rate = 0.99975f;
        alns_cfg.initial_temp_factor = 0.30f;
        alns_cfg.max_removal_fraction = 0.15f;
        alns_cfg.min_removal = 3;
        alns_cfg.stagnation_threshold = 2000;
        alns_cfg.reheat_factor = 0.5f;
        alns_cfg.num_gpus = args.num_gpus;
        alns_cfg.solutions_per_gpu = solutions_per_gpu;
        alns_cfg.history_slots_per_block = 0;
        alns_cfg.history_warmup_fraction = 0.0f;
        alns_cfg.verbose = true;

        std::printf("\n=== Phase 1: ALNS ===\n");
        std::printf("  GPUs:            %d\n", args.num_gpus);
        std::printf("  Solutions/GPU:   %d\n", solutions_per_gpu);
        std::printf("  Time limit:      %ds\n", args.alns_time);

        // Use TSPConfig::load_problem to load directly, or construct manually
        TSPConfig::ProblemData alns_data;
        alns_data.num_cities = instance.n;
        alns_data.distances = instance.distances.data();  // host pointer; ALNS uploads internally
        alns_data.pitch = instance.n;

        auto alns_start = std::chrono::high_resolution_clock::now();
        alns::MultiGPUSolver<TSPConfig> solver(alns_cfg);
        auto best_sol = solver.solve(alns_data);
        auto alns_end = std::chrono::high_resolution_clock::now();
        alns_time_s = std::chrono::duration<double>(alns_end - alns_start).count();

        alns_best_obj = best_sol.total_distance;
        std::printf("ALNS completed:\n");
        std::printf("  Best distance: %.2f in %.1fs\n", alns_best_obj, alns_time_s);

        // Convert ALNS tour to chromosome
        warm_chromosome = tourToChromosome(best_sol.tour, instance.n);
    }

    // --- Configure BRKGA ---
    auto cfg = brkga3::BrkgaConfig::Builder()
        .chromosomeLength(instance.n)
        .decodeMode(brkga3::DecodeMode::PERMUTATION)
        .optimizationSense(brkga3::OptimizationSense::MINIMIZE)
        .populationSize(args.pop_size)
        .numElites(25)
        .numMutants(25)
        .numParents(2, brkga3::BiasType::LINEAR, 1)
        .numGpus(args.num_gpus)
        .numPopulations(args.num_pops)
        .migrationInterval(args.migration_interval)
        .numElitesToMigrate(2)
        .threadsPerBlock(256)
        .seed(args.seed)
        .build();

    // Override bias CDF to match paper's rho=0.75 (classic 2-parent BRKGA)
    cfg.bias_cdf = {0.75f, 1.0f};

    std::printf("\nBRKGA Configuration:\n");
    std::printf("  GPUs:        %u\n", cfg.num_gpus);
    std::printf("  Pops/GPU:    %u\n", cfg.num_populations);
    std::printf("  Total pops:  %u\n", cfg.totalPopulations());
    std::printf("  Pop size:    %u (per population)\n", cfg.population_size);
    std::printf("  Elites:      %u\n", cfg.num_elites);
    std::printf("  Mutants:     %u\n", cfg.num_mutants);
    std::printf("  Crossover:   %u\n", cfg.num_crossover);
    std::printf("  Parents:     %u\n", cfg.num_parents);
    std::printf("  Generations: %d\n", args.generations);
    if (!args.warm_start_file.empty())
        std::printf("  Warm-start:  %s\n", args.warm_start_file.c_str());
    if (args.local_search)
        std::printf("  Local search: enabled (2-opt)\n");

    // --- Create decoder factory ---
    auto decoder_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuDecoder> {
        return std::make_unique<tsp::TspDecoder>(instance.distances, instance.n);
    };

    // --- Create local search factory (optional) ---
    brkga3::Brkga::LocalSearchFactory ls_factory = nullptr;
    if (args.local_search) {
        ls_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuLocalSearch> {
            return std::make_unique<tsp::TspLocalSearch>(instance.distances, instance.n);
        };
    }

    // --- Initialize BRKGA ---
    std::printf("\nInitializing BRKGA...\n");
    brkga3::Brkga brkga(cfg, decoder_factory, ls_factory);

    // --- ALNS warm-start injection ---
    if (!warm_chromosome.empty()) {
        brkga.injectChromosome(warm_chromosome);
        auto init_best = brkga.getBestFitness();
        std::printf("  ALNS best:  %.2f\n", alns_best_obj);
        std::printf("  BRKGA best after injection: %.2f\n", init_best);
        float rel_err = std::abs(init_best - alns_best_obj) / std::max(alns_best_obj, 1e-9f);
        if (rel_err < 0.001f)
            std::printf("  Warm-start fidelity: PASS (err=%.4f%%)\n", rel_err * 100.0f);
        else
            std::printf("  Warm-start fidelity: MISMATCH (err=%.4f%%)\n", rel_err * 100.0f);
    }

    // --- File-based warm-start injection ---
    if (!args.warm_start_file.empty()) {
        std::printf("Loading warm-start solution from: %s\n", args.warm_start_file.c_str());
        auto json = json_reader::readFile(args.warm_start_file);
        auto tour = json_reader::readIntArray(json, "tour");

        if (tour.size() != instance.n) {
            std::fprintf(stderr, "Error: warm-start tour has %zu cities, expected %u\n",
                         tour.size(), instance.n);
            return 1;
        }

        float alns_obj = json_reader::readFloat(json, "total_distance");
        std::printf("  ALNS objective: %.2f\n", alns_obj);

        auto genes = tourToChromosome(tour, instance.n);
        brkga.injectChromosome(genes);

        auto init_best = brkga.getBestFitness();
        std::printf("  BRKGA initial best after injection: %.2f\n", init_best);
    }

    // --- Run evolution ---
    std::printf("\nStarting evolution...\n");
    auto t_start = std::chrono::high_resolution_clock::now();

    for (int g = 1; g <= args.generations; ++g) {
        brkga.evolve();

        if (g % 100 == 0 || g == 1) {
            auto best = brkga.getBestFitness();
            auto t_now = std::chrono::high_resolution_clock::now();
            double elapsed_s = std::chrono::duration<double>(t_now - t_start).count();
            std::printf("  Gen %5d | Best: %12.2f | Time: %.3fs\n",
                        g, best, elapsed_s);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double evo_s = std::chrono::duration<double>(t_end - t_start).count();

    // --- Results ---
    auto best_fitness = brkga.getBestFitness();
    auto best_perm = brkga.getBestPermutation();

    std::printf("\n--- Results ---\n");
    std::printf("Best fitness: %.2f\n", best_fitness);
    std::printf("ALNS time:    %.3f s\n", alns_time_s);
    std::printf("BRKGA time:   %.3f s\n", evo_s);
    std::printf("Total time:   %.3f s\n", alns_time_s + evo_s);
    std::printf("Time/gen:     %.3f ms\n", evo_s / args.generations * 1000.0);
    std::printf("Tour: ");
    for (std::uint32_t i = 0; i < std::min(instance.n, 20u); ++i) {
        std::printf("%u ", best_perm[i]);
    }
    if (instance.n > 20) std::printf("...");
    std::printf("\n");

    if (instance.optimal > 0) {
        float gap = (best_fitness - instance.optimal) / instance.optimal * 100.0f;
        std::printf("Known optimal: %.2f (gap: %.2f%%)\n",
                    instance.optimal, gap);
    }

    return 0;
}
