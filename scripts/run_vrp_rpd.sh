#!/usr/bin/env bash
# Run BRKGA3 on a bundled VRP-RPD instance with the paper agent/resource config.
#
#   ./scripts/run_vrp_rpd.sh <instance> [seed]
#
# Example:
#   ./scripts/run_vrp_rpd.sh gr17
#   ./scripts/run_vrp_rpd.sh berlin52 123
#
# Instances: gr17 gr21 gr24 bays29 gr48 eil51 berlin52 kroA100 eil101
#            gr202 gr431 gr666 rat783 dsj1000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/build/brkga3_vrp_rpd"
DATA="$ROOT/data/vrp_rpd"

INST="${1:?usage: run_vrp_rpd.sh <instance> [seed]}"
SEED="${2:-42}"

TT="$DATA/$INST/distance_matrix/${INST}_matrix.csv"
PROC="$DATA/$INST/job_times/base/job_times.csv"

if [[ ! -x "$BIN" ]]; then
    echo "Build first:  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j" >&2
    exit 1
fi
if [[ ! -f "$TT" || ! -f "$PROC" ]]; then
    echo "Missing data for '$INST' (looked in $DATA/$INST)" >&2
    exit 1
fi

# Paper configs (Table 5): 3 agents / 5 resources for gr17,gr21; 6/4 otherwise.
case "$INST" in
    gr17|gr21) AGENTS=3; RES=5 ;;
    *)         AGENTS=6; RES=4 ;;
esac

# Scale population / generations / ALNS warm-start time by instance size.
N=$(wc -l < "$TT")
POP=512; GENS=5000; ALNS=30
if (( N >= 100 )); then POP=1024; GENS=10000; ALNS=30;  fi
if (( N >= 200 )); then POP=1024; GENS=10000; ALNS=60;  fi
if (( N >= 500 )); then POP=1024; GENS=10000; ALNS=300; fi

NUM_GPUS=8
NUM_POPS=3

echo "VRP-RPD $INST | n=$N | agents=$AGENTS res=$RES | gpus=$NUM_GPUS pops=$NUM_POPS pop=$POP gens=$GENS alns=${ALNS}s seed=$SEED"
exec "$BIN" "$TT" "$PROC" "$AGENTS" "$RES" "$NUM_GPUS" "$NUM_POPS" "$POP" "$GENS" "$SEED" --alns-time "$ALNS"
