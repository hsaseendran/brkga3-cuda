# BrkgaCuda 3.0

A multi-GPU, CUDA-accelerated **Biased Random-Key Genetic Algorithm (BRKGA)** framework
with an island model, asynchronous migration, and a hybrid GPU sort. This repository
bundles the core framework, four worked problems, and all the benchmark data needed to
reproduce runs out of the box.

| Problem | Executable | Data dir | Warm-start |
|---------|-----------|----------|------------|
| TSP — Travelling Salesman | `brkga3_tsp` | `data/tsp/` | ALNS (optional) |
| CVRP — Capacitated Vehicle Routing | `brkga3_cvrp` | `data/cvrp/` | JSON (optional) |
| SCP — Set Cover | `brkga3_scp` | `data/scp/` | JSON (optional) |
| VRP-RPD — Vehicle Routing with Release+Processing-time Decisions | `brkga3_vrp_rpd` | `data/vrp_rpd/` | ALNS (built-in) |

The ALNS framework used for warm-starting TSP and VRP-RPD is **vendored** under
[`third_party/alns/`](third_party/alns/) — there are no external paths to configure.

---

## 1. Requirements

- NVIDIA GPU(s). The build defaults to **SM 8.9** (L40S / RTX 40xx). For other GPUs set
  `-DCMAKE_CUDA_ARCHITECTURES` (see below): `80`=A100, `86`=A10/RTX 30xx, `90`=H100.
- **CUDA Toolkit ≥ 12.0** (provides `nvcc`, cuRAND, and CUB). Tested with CUDA 12.8.
- **CMake ≥ 3.18**
- A C++17 host compiler (GCC/Clang).

CUB and cuRAND ship with the CUDA Toolkit — there is nothing else to install.

## 2. Build

```bash
git clone <your-repo-url> brkga3-cuda
cd brkga3-cuda
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To target a different GPU architecture (or several):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90"
cmake --build build -j
```

The executables land in `build/`:
`brkga3_tsp`, `brkga3_cvrp`, `brkga3_scp`, `brkga3_vrp_rpd`.

## 3. Running each problem

All solvers print a usage line if you run them with no arguments. Positional arguments are
optional and fall back to sensible defaults; `[num_gpus]` controls how many GPUs the island
model spans.

### VRP-RPD (primary)

```
brkga3_vrp_rpd <tt_csv> <proc_csv> [agents] [resources] \
               [num_gpus] [num_pops] [pop_size] [gens] [seed] \
               [--alns-time N] [--alns-solutions N]
```

- `tt_csv`  — N×N travel-time matrix (`data/vrp_rpd/<inst>/distance_matrix/<inst>_matrix.csv`)
- `proc_csv` — per-customer processing times (`data/vrp_rpd/<inst>/job_times/base/job_times.csv`)
- `agents` / `resources` — fleet size and resources per agent (paper configs: `3 5` for
  `gr17`/`gr21`, `6 4` for the rest)
- `--alns-time N` — seconds of ALNS warm-start before BRKGA takes over (default 30)

Example — `gr17` on 8 GPUs, 3 populations each, 30 s ALNS warm-start:

```bash
./build/brkga3_vrp_rpd \
    data/vrp_rpd/gr17/distance_matrix/gr17_matrix.csv \
    data/vrp_rpd/gr17/job_times/base/job_times.csv \
    3 5  8 3 512 5000 42  --alns-time 30
```

Or use the helper, which fills in the paper agent/resource config and scales pop/gens by
instance size:

```bash
./scripts/run_vrp_rpd.sh gr17            # single instance, 8 GPUs
./scripts/run_vrp_rpd.sh berlin52 42     # with a seed
```

Bundled VRP-RPD instances (14): `gr17 gr21 gr24 bays29 gr48 eil51 berlin52 kroA100 eil101
gr202 gr431 gr666 rat783 dsj1000`.

### TSP

```
brkga3_tsp <tsp_file> [num_gpus] [num_pops] [pop_size] [gens] [seed] [--warm-start <json>] [--local-search]
```

```bash
./build/brkga3_tsp data/tsp/tsplib/a280.tsp 8 3 2048 1000 42 --local-search
```

### CVRP

```
brkga3_cvrp <vrp_file> [num_gpus] [num_pops] [pop_size] [max_gens] [seed] [--warm-start <json>]
```

```bash
./build/brkga3_cvrp data/cvrp/set-x/X-n115-k10.vrp 8 3 512 1000 42
```

### SCP

```
brkga3_scp <scp_file> [num_gpus] [num_pops] [pop_size] [gens] [seed] [--warm-start <json>]
```

```bash
./build/brkga3_scp data/scp/scplib/scp41.txt 8 3 512 1000 42
```

## 4. Data formats

- **TSP** — TSPLIB (`NODE_COORD_SECTION`, `EUC_2D`, …). See `data/tsp/tsplib/`.
- **CVRP** — CVRPLIB (`NODE_COORD_SECTION` + `DEMAND_SECTION` + `CAPACITY`). `.sol` files
  hold known optima. See `data/cvrp/set-x/`.
- **SCP** — OR-Library set-cover format. See `data/scp/scplib/`.
- **VRP-RPD** — two CSVs per instance:
  - `distance_matrix/<inst>_matrix.csv` — comma-separated N×N travel-time matrix (row 0 / col 0
    is the depot).
  - `job_times/base/job_times.csv` — `customer_id,processing_time` (header optional; depot
    has no job).

  Only the **base** job-time variant is bundled. The original benchmark generator produces
  scaled variants (`2x`, `5x`, `1R10`, `1R20`); regenerate them with your own scripts if
  needed — the loader accepts any single-`base/job_times.csv` path you point it at.

## 5. Repository layout

```
brkga3-cuda/
├── CMakeLists.txt            # top-level build (4 example targets)
├── include/brkga3/          # public framework headers
├── src/                     # framework core (BRKGA, populations, island manager, kernels)
├── examples/
│   ├── common/              # shared helpers (json_reader, …)
│   ├── tsp/  cvrp/  scp/  vrp_rpd/
├── third_party/alns/        # vendored, header-only ALNS (warm-start for tsp & vrp_rpd)
├── data/                    # tsp/ cvrp/ scp/ vrp_rpd/  (ready to run)
└── scripts/                 # convenience runners
```

## 6. Notes

- The island model uses **one population per GPU by default**; `num_pops` runs that many
  populations *per GPU*. Migration between islands is asynchronous (no global barrier).
- TSP and VRP-RPD compile against the vendored ALNS headers; CVRP and SCP have no external
  dependency.
- This is a research codebase. Parameters that worked well in our experiments are encoded in
  `scripts/run_vrp_rpd.sh`; treat them as starting points, not tuned optima for your hardware.
