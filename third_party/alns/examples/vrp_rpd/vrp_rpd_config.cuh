#pragma once

// ============================================================================
// VRP-RPD (Vehicle Routing Problem with Release and Pickup-Delivery)
// ALNS Framework Configurator
// ============================================================================
//
// Features:
//   - Multiple agents (vehicles) with capacity constraints
//   - Each customer requires a DROP-OFF followed by a PICK-UP
//   - Cross-agent pickup: drop on agent A, pick on agent B
//   - Objective: minimize makespan (max completion time across all agents)
//   - Inventory constraints: agents carry limited resources
//   - Precedence: pickup must wait for drop-off + processing time
//
// Destroy operators:
//   0: Random removal (generic)
//   1: Worst removal (generic)
//   2: Shaw/relatedness removal (generic)
//   3: Cluster removal (generic)
//   4: Route removal (custom)
//   5: Critical path removal (custom)
//
// Repair operators (ALL custom due to paired drop/pick insertion):
//   0: Greedy repair (makespan-aware)
//   1: Regret-2 repair
//   2: Regret-3 repair
//   3: Regret-M repair (regret across all agents)

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <set>
#include <cmath>
#include <iostream>

#include <alns/gpu/rng.cuh>
#include <alns/gpu/gpu_utils.cuh>
#include <alns/operators/generic_destroy.cuh>

// ============================================================================
// OPERATION ID ENCODING (16-bit)
// ============================================================================
//   Bits [0-9]:   customer_id (0-1023)
//   Bit  [10]:    operation_type (0=DROP_OFF, 1=PICK_UP)
//   Bits [11-15]: agent_id (0-31)

typedef uint16_t OperationID;

static constexpr int OP_DROP_OFF = 0;
static constexpr int OP_PICK_UP = 1;

__host__ __device__ __forceinline__
OperationID vrp_makeOperationID(int customer, int op_type, int agent) {
    return static_cast<OperationID>(
        (customer & 0x3FF) | ((op_type & 0x1) << 10) | ((agent & 0x1F) << 11));
}

__host__ __device__ __forceinline__
int vrp_getCustomer(OperationID op_id) { return op_id & 0x3FF; }

__host__ __device__ __forceinline__
int vrp_getOpType(OperationID op_id) { return (op_id >> 10) & 0x1; }

__host__ __device__ __forceinline__
int vrp_getAgent(OperationID op_id) { return (op_id >> 11) & 0x1F; }

// ============================================================================
// VRP-RPD CONFIGURATOR
// ============================================================================

struct VRPRPDConfig {

    // ========================================================================
    // CONSTANTS
    // ========================================================================

    static constexpr int MAX_CUSTOMERS = 1024;
    static constexpr int MAX_AGENTS = 32;
    static constexpr int MAX_ROUTE_LENGTH = 512;

    static constexpr int MAX_ELEMENTS = MAX_CUSTOMERS;
    static constexpr int MAX_COMPONENTS = MAX_AGENTS;
    static constexpr int MAX_COMPONENT_SIZE = MAX_ROUTE_LENGTH;
    static constexpr int NUM_DESTROY_OPS = 6;
    static constexpr int NUM_REPAIR_OPS = 4;
    static constexpr bool MINIMIZE = true;
    static constexpr int MAX_CACHED_AGENTS = 8;
    static constexpr int SHARED_MEM_BYTES = 8192;  // reduction buffers only

    // ========================================================================
    // TYPES
    // ========================================================================

    struct alignas(256) Solution {
        // Per-agent route data
        OperationID route_ops[MAX_AGENTS][MAX_ROUTE_LENGTH];
        int16_t route_lengths[MAX_AGENTS];
        float completion_times[MAX_AGENTS];

        // Customer-indexed fast lookup
        int8_t dropoff_agent[MAX_CUSTOMERS];
        int8_t pickup_agent[MAX_CUSTOMERS];
        int16_t dropoff_position[MAX_CUSTOMERS];
        int16_t pickup_position[MAX_CUSTOMERS];

        // Timing
        float dropoff_time[MAX_CUSTOMERS];
        float pickup_ready_time[MAX_CUSTOMERS];
        float pickup_actual_time[MAX_CUSTOMERS];

        // Solution quality (objective = makespan)
        float objective;
        float total_travel_time;
        uint32_t hash;
        uint32_t feasibility_flags;
        uint32_t _padding[2];
    };

    struct ProblemData {
        float* travel_times;       // (num_locations x num_locations) matrix
        float* processing_times;   // [num_customers] array
        int num_customers;
        int num_agents;
        int resources_per_agent;
        int num_locations;         // num_customers + 1
        int travel_pitch;          // row stride for travel_times
        float max_travel_time;
    };

    // Host-side solution
    struct Operation {
        int customer;
        int type;  // 0=DROP, 1=PICK
        float scheduled_time;
    };

    struct Route {
        int agent_id;
        std::vector<Operation> operations;
        float completion_time;
    };

    struct HostSolution {
        std::vector<Route> routes;
        float makespan;
        float total_travel_time;
        bool is_feasible;
    };

    // ========================================================================
    // INTERNAL HELPER: INSERTION RESULT
    // ========================================================================

    struct InsertionResult {
        float cost;
        int drop_agent;
        int drop_pos;
        int pick_agent;
        int pick_pos;
        bool feasible;
    };

    // ========================================================================
    // DEVICE FUNCTIONS: EVALUATION
    // ========================================================================

    __device__ static float evaluate(const Solution& sol, const ProblemData& data) {
        // Two-pass makespan computation for cross-agent timing
        float pickup_ready[MAX_CUSTOMERS];
        for (int c = 0; c < data.num_customers; c++) pickup_ready[c] = 0.0f;

        // Pass 1: compute all DROP times
        for (int agent = 0; agent < data.num_agents; agent++) {
            int route_len = sol.route_lengths[agent];
            float time = 0.0f;
            int location = 0;
            for (int i = 0; i < route_len; i++) {
                OperationID op = sol.route_ops[agent][i];
                int c = vrp_getCustomer(op);
                int type = vrp_getOpType(op);
                time += data.travel_times[location * data.travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    pickup_ready[c] = time + data.processing_times[c];
                } else {
                    time = fmaxf(time, pickup_ready[c]);
                }
                location = c + 1;
            }
        }

        // Pass 2: recompute with correct pickup_ready for all PICKs
        float makespan = 0.0f;
        for (int agent = 0; agent < data.num_agents; agent++) {
            int route_len = sol.route_lengths[agent];
            float time = 0.0f;
            int location = 0;
            for (int i = 0; i < route_len; i++) {
                OperationID op = sol.route_ops[agent][i];
                int c = vrp_getCustomer(op);
                int type = vrp_getOpType(op);
                time += data.travel_times[location * data.travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    pickup_ready[c] = time + data.processing_times[c];
                } else {
                    time = fmaxf(time, pickup_ready[c]);
                }
                location = c + 1;
            }
            time += data.travel_times[location * data.travel_pitch + 0];
            makespan = fmaxf(makespan, time);
        }
        return makespan;
    }

    __device__ static uint32_t check_feasibility(const Solution& sol,
                                                  const ProblemData& data) {
        uint32_t flags = 0;
        for (int agent = 0; agent < data.num_agents; agent++) {
            int inventory = data.resources_per_agent;
            for (int i = 0; i < sol.route_lengths[agent]; i++) {
                int type = vrp_getOpType(sol.route_ops[agent][i]);
                if (type == OP_DROP_OFF) {
                    if (inventory <= 0) flags |= 1;
                    inventory--;
                } else {
                    if (inventory >= data.resources_per_agent) flags |= 1;
                    inventory++;
                }
            }
        }
        // Check all customers assigned
        for (int c = 0; c < data.num_customers; c++) {
            if (sol.dropoff_agent[c] < 0 || sol.pickup_agent[c] < 0) flags |= 2;
        }
        return flags;
    }

    // ========================================================================
    // DEVICE FUNCTIONS: ELEMENT ACCESS
    // ========================================================================

    __device__ static int get_num_elements(const ProblemData& data) {
        return data.num_customers;
    }

    __device__ static int get_num_components(const Solution& sol, const ProblemData& data) {
        return data.num_agents;
    }

    __device__ static int get_element_component(const Solution& sol, int element_id) {
        return sol.dropoff_agent[element_id];
    }

    __device__ static int get_element_position(const Solution& sol, int element_id) {
        return sol.dropoff_position[element_id];
    }

    __device__ static int get_component_size(const Solution& sol, int component_id) {
        return sol.route_lengths[component_id];
    }

    __device__ static bool is_assigned(const Solution& sol, int element_id) {
        return sol.dropoff_agent[element_id] >= 0;
    }

    // ========================================================================
    // DEVICE FUNCTIONS: ELEMENT MUTATION
    // ========================================================================

    __device__ static void remove_element(Solution& sol, int customer,
                                           const ProblemData& data) {
        // Remove drop-off
        int drop_agent = sol.dropoff_agent[customer];
        if (drop_agent >= 0) {
            int drop_pos = sol.dropoff_position[customer];
            int route_len = sol.route_lengths[drop_agent];
            for (int i = drop_pos; i < route_len - 1; i++)
                sol.route_ops[drop_agent][i] = sol.route_ops[drop_agent][i + 1];
            sol.route_lengths[drop_agent]--;
            for (int c = 0; c < data.num_customers; c++) {
                if (sol.dropoff_agent[c] == drop_agent && sol.dropoff_position[c] > drop_pos)
                    sol.dropoff_position[c]--;
                if (sol.pickup_agent[c] == drop_agent && sol.pickup_position[c] > drop_pos)
                    sol.pickup_position[c]--;
            }
            sol.dropoff_agent[customer] = -1;
            sol.dropoff_position[customer] = -1;
        }

        // Remove pick-up
        int pick_agent = sol.pickup_agent[customer];
        if (pick_agent >= 0) {
            int pick_pos = sol.pickup_position[customer];
            int route_len = sol.route_lengths[pick_agent];
            for (int i = pick_pos; i < route_len - 1; i++)
                sol.route_ops[pick_agent][i] = sol.route_ops[pick_agent][i + 1];
            sol.route_lengths[pick_agent]--;
            for (int c = 0; c < data.num_customers; c++) {
                if (sol.dropoff_agent[c] == pick_agent && sol.dropoff_position[c] > pick_pos)
                    sol.dropoff_position[c]--;
                if (sol.pickup_agent[c] == pick_agent && sol.pickup_position[c] > pick_pos)
                    sol.pickup_position[c]--;
            }
            sol.pickup_agent[customer] = -1;
            sol.pickup_position[customer] = -1;
        }
    }

    // Same-agent insertion (component = agent, position = drop position)
    // Pickup placed right after drop for simplicity. Used by generic operators.
    __device__ static bool insert_element(Solution& sol, int customer,
                                           int component, int position,
                                           const ProblemData& data) {
        int agent = component;
        int drop_pos = position;
        int pick_pos = drop_pos + 1;
        insert_customer(sol, customer, agent, drop_pos, agent, pick_pos, data);
        return true;
    }

    // Full insertion with separate drop/pick agents and positions
    __device__ static void insert_customer(Solution& sol, int customer,
                                            int drop_agent, int drop_pos,
                                            int pick_agent, int pick_pos,
                                            const ProblemData& data) {
        // Insert drop-off
        int drop_route_len = sol.route_lengths[drop_agent];
        for (int i = drop_route_len; i > drop_pos; i--)
            sol.route_ops[drop_agent][i] = sol.route_ops[drop_agent][i - 1];
        sol.route_ops[drop_agent][drop_pos] = vrp_makeOperationID(customer, OP_DROP_OFF, drop_agent);
        sol.route_lengths[drop_agent]++;
        for (int c = 0; c < data.num_customers; c++) {
            if (sol.dropoff_agent[c] == drop_agent && sol.dropoff_position[c] >= drop_pos)
                sol.dropoff_position[c]++;
            if (sol.pickup_agent[c] == drop_agent && sol.pickup_position[c] >= drop_pos)
                sol.pickup_position[c]++;
        }
        sol.dropoff_agent[customer] = drop_agent;
        sol.dropoff_position[customer] = drop_pos;

        // Insert pick-up
        int pick_route_len = sol.route_lengths[pick_agent];
        for (int i = pick_route_len; i > pick_pos; i--)
            sol.route_ops[pick_agent][i] = sol.route_ops[pick_agent][i - 1];
        sol.route_ops[pick_agent][pick_pos] = vrp_makeOperationID(customer, OP_PICK_UP, pick_agent);
        sol.route_lengths[pick_agent]++;
        for (int c = 0; c < data.num_customers; c++) {
            if (sol.dropoff_agent[c] == pick_agent && sol.dropoff_position[c] >= pick_pos)
                sol.dropoff_position[c]++;
            if (sol.pickup_agent[c] == pick_agent && sol.pickup_position[c] >= pick_pos)
                sol.pickup_position[c]++;
        }
        sol.pickup_agent[customer] = pick_agent;
        sol.pickup_position[customer] = pick_pos;
    }

    // ========================================================================
    // DEVICE FUNCTIONS: COST FUNCTIONS
    // ========================================================================

    __device__ static float removal_cost(const Solution& sol, int customer,
                                          const ProblemData& data) {
        float total_delta = 0.0f;
        int drop_agent = sol.dropoff_agent[customer];
        int pick_agent = sol.pickup_agent[customer];

        if (drop_agent >= 0) {
            int drop_pos = sol.dropoff_position[customer];
            int route_len = sol.route_lengths[drop_agent];
            int pred_loc = (drop_pos > 0) ?
                vrp_getCustomer(sol.route_ops[drop_agent][drop_pos - 1]) + 1 : 0;
            int curr_loc = customer + 1;
            int succ_loc = (drop_pos < route_len - 1) ?
                vrp_getCustomer(sol.route_ops[drop_agent][drop_pos + 1]) + 1 : 0;
            float old_cost = data.travel_times[pred_loc * data.travel_pitch + curr_loc] +
                             data.travel_times[curr_loc * data.travel_pitch + succ_loc];
            float new_cost = data.travel_times[pred_loc * data.travel_pitch + succ_loc];
            total_delta += new_cost - old_cost;
        }

        if (pick_agent >= 0 && pick_agent != drop_agent) {
            int pick_pos = sol.pickup_position[customer];
            int route_len = sol.route_lengths[pick_agent];
            int pred_loc = (pick_pos > 0) ?
                vrp_getCustomer(sol.route_ops[pick_agent][pick_pos - 1]) + 1 : 0;
            int curr_loc = customer + 1;
            int succ_loc = (pick_pos < route_len - 1) ?
                vrp_getCustomer(sol.route_ops[pick_agent][pick_pos + 1]) + 1 : 0;
            float old_cost = data.travel_times[pred_loc * data.travel_pitch + curr_loc] +
                             data.travel_times[curr_loc * data.travel_pitch + succ_loc];
            float new_cost = data.travel_times[pred_loc * data.travel_pitch + succ_loc];
            total_delta += new_cost - old_cost;
        }

        return -total_delta;  // Positive = good to remove
    }

    __device__ static float relatedness(const Solution& sol, int i, int j,
                                         const ProblemData& data) {
        const float phi = 9.0f, chi = 3.0f, omega = 5.0f;
        float dist = data.travel_times[(i + 1) * data.travel_pitch + (j + 1)];
        float time_diff = fabsf(sol.dropoff_time[i] - sol.dropoff_time[j]);
        float agent_term = 0.0f;
        if (sol.dropoff_agent[i] != sol.dropoff_agent[j]) agent_term += omega * 0.5f;
        if (sol.pickup_agent[i] != sol.pickup_agent[j]) agent_term += omega * 0.5f;
        return phi * dist + chi * time_diff + agent_term;
    }

    __device__ static float element_distance(int a, int b, const ProblemData& data) {
        return data.travel_times[(a + 1) * data.travel_pitch + (b + 1)];
    }

    // These are required by the interface but VRP-RPD uses custom repair
    __device__ static int num_insertion_positions(const Solution& sol, int element_id,
                                                   int component, const ProblemData& data) {
        return sol.route_lengths[component] + 1;
    }

    __device__ static float insertion_cost(const Solution& sol, int element_id,
                                            int component, int position,
                                            const ProblemData& data) {
        int agent = component;
        int drop_pos = position;
        int route_len = sol.route_lengths[agent];

        // Quick travel cost estimate for drop insertion
        int pred_loc = (drop_pos > 0) ?
            vrp_getCustomer(sol.route_ops[agent][drop_pos - 1]) + 1 : 0;
        int succ_loc = (drop_pos < route_len) ?
            vrp_getCustomer(sol.route_ops[agent][drop_pos]) + 1 : 0;
        int curr_loc = element_id + 1;

        float old_cost = data.travel_times[pred_loc * data.travel_pitch + succ_loc];
        float new_cost = data.travel_times[pred_loc * data.travel_pitch + curr_loc] +
                         data.travel_times[curr_loc * data.travel_pitch + succ_loc];
        return new_cost - old_cost;
    }

    // ========================================================================
    // DEVICE FUNCTIONS: CUSTOM DESTROY OPERATORS
    // ========================================================================

    __device__ static void destroy_route(Solution& sol, int* removed,
                                          int& num_removed, int removal_size,
                                          const ProblemData& data,
                                          alns::XorShift128& rng) {
        int non_empty[MAX_AGENTS];
        int num_non_empty = 0;
        for (int a = 0; a < data.num_agents; a++) {
            if (sol.route_lengths[a] > 0) non_empty[num_non_empty++] = a;
        }
        if (num_non_empty == 0) { num_removed = 0; return; }

        int agent = non_empty[rng.nextInt(num_non_empty)];
        int route_len = sol.route_lengths[agent];
        bool seen[MAX_CUSTOMERS];
        for (int c = 0; c < data.num_customers; c++) seen[c] = false;

        int customers[MAX_ROUTE_LENGTH];
        int count = 0;
        for (int i = 0; i < route_len && count < removal_size; i++) {
            int c = vrp_getCustomer(sol.route_ops[agent][i]);
            if (!seen[c]) { seen[c] = true; customers[count++] = c; }
        }

        num_removed = 0;
        for (int i = 0; i < count; i++) {
            removed[num_removed++] = customers[i];
            remove_element(sol, customers[i], data);
        }
    }

    __device__ static void destroy_critical_path(Solution& sol, int* removed,
                                                  int& num_removed, int removal_size,
                                                  const ProblemData& data,
                                                  alns::XorShift128& rng) {
        int critical_agent = 0;
        float max_completion = 0.0f;
        for (int a = 0; a < data.num_agents; a++) {
            if (sol.completion_times[a] > max_completion) {
                max_completion = sol.completion_times[a];
                critical_agent = a;
            }
        }

        int route_len = sol.route_lengths[critical_agent];
        if (route_len == 0) {
            alns::generic_random_destroy<VRPRPDConfig>(sol, removed, num_removed,
                                                       removal_size, data, rng);
            return;
        }

        bool seen[MAX_CUSTOMERS];
        for (int c = 0; c < data.num_customers; c++) seen[c] = false;

        int customers[MAX_ROUTE_LENGTH];
        int count = 0;
        for (int i = 0; i < route_len && count < removal_size; i++) {
            int c = vrp_getCustomer(sol.route_ops[critical_agent][i]);
            if (!seen[c]) { seen[c] = true; customers[count++] = c; }
        }

        // Shuffle
        for (int i = count - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int temp = customers[i]; customers[i] = customers[j]; customers[j] = temp;
        }

        num_removed = 0;
        int to_remove = min(removal_size, count);
        for (int i = 0; i < to_remove; i++) {
            removed[num_removed++] = customers[i];
            remove_element(sol, customers[i], data);
        }

        // If we need more, take from other routes
        if (num_removed < removal_size) {
            for (int a = 0; a < data.num_agents && num_removed < removal_size; a++) {
                if (a == critical_agent) continue;
                route_len = sol.route_lengths[a];
                for (int i = 0; i < route_len && num_removed < removal_size; i++) {
                    int c = vrp_getCustomer(sol.route_ops[a][i]);
                    if (sol.dropoff_agent[c] >= 0) {
                        removed[num_removed++] = c;
                        remove_element(sol, c, data);
                    }
                }
            }
        }
    }

    // ========================================================================
    // DEVICE FUNCTIONS: ROUTE PREFIX CACHE
    //
    // Precomputes per-position data for O(1) insertion cost evaluation.
    // Without this, each insertion eval walks the whole route O(L).
    // With this, insertion eval is O(1) travel lookups + O(1) arithmetic.
    //
    // For each position i in route[agent]:
    //   pfx_time[i] — cumulative arrival time at position i
    //   pfx_loc[i]  — location (customer+1 or 0=depot) at position i
    //   pfx_inv[i]  — inventory BEFORE executing operation at position i
    //
    // pfx_time[L] / pfx_loc[L] / pfx_inv[L] represent the state after
    // the last operation (before return to depot).
    // ========================================================================

    // Compact route cache — stored in per-thread local memory or shared memory.
    // Uses int16 for loc/inv to halve memory. Max route length capped at 512.
    static constexpr int CACHE_MAX_LEN = MAX_ROUTE_LENGTH;

    struct RouteCache {
        float   pfx_time[CACHE_MAX_LEN + 1];
        int16_t pfx_loc[CACHE_MAX_LEN + 1];
        int8_t  pfx_inv[CACHE_MAX_LEN + 1];
        int16_t len;
        float   completion;
    };
    // Size per cache: 512*4 + 512*2 + 512*1 + 4 + 2 + padding ≈ 3590 bytes
    // For 6 agents in shared mem: ~21.5 KB — fits in 48 KB shared memory

    __device__ static void buildRouteCache(
        RouteCache& rc, const Solution& sol, const ProblemData& data, int agent) {

        int L = sol.route_lengths[agent];
        rc.len = static_cast<int16_t>(L);
        float time = 0.0f;
        int loc = 0;
        int inv = data.resources_per_agent;

        rc.pfx_time[0] = 0.0f;
        rc.pfx_loc[0] = 0;
        rc.pfx_inv[0] = static_cast<int8_t>(inv);

        for (int i = 0; i < L; i++) {
            OperationID op = sol.route_ops[agent][i];
            int c = vrp_getCustomer(op);
            int type = vrp_getOpType(op);
            float travel = data.travel_times[loc * data.travel_pitch + (c + 1)];
            time += travel;
            if (type == OP_DROP_OFF) {
                inv--;
            } else {
                float ready = sol.pickup_ready_time[c];
                time = fmaxf(time, ready);
                inv++;
            }
            loc = c + 1;
            rc.pfx_time[i + 1] = time;
            rc.pfx_loc[i + 1] = static_cast<int16_t>(loc);
            rc.pfx_inv[i + 1] = static_cast<int8_t>(inv);
        }
        rc.completion = time + data.travel_times[loc * data.travel_pitch + 0];
    }

    // Evaluate completion time for route 'agent' if we insert a DROP at drop_pos.
    // Returns the new completion time, and writes the drop arrival time to *out_drop_time.
    // O(L) suffix scan from drop_pos (unavoidable due to wait-time cascading),
    // but avoids the O(L) prefix walk that was previously done for EVERY candidate.
    __device__ static float evalDropInsertion(
        const RouteCache& rc, const Solution& sol, const ProblemData& data,
        int agent, int customer, int drop_pos, float* out_drop_time) {

        // Check inventory feasibility at drop_pos
        if (rc.pfx_inv[drop_pos] <= 0) return FLT_MAX;

        int pred_loc = rc.pfx_loc[drop_pos];
        int succ_loc = (drop_pos < rc.len) ?
            vrp_getCustomer(sol.route_ops[agent][drop_pos]) + 1 : 0;
        int cust_loc = customer + 1;

        // Time up to drop_pos from prefix cache
        float time = rc.pfx_time[drop_pos];
        // Travel to the inserted customer
        time += data.travel_times[pred_loc * data.travel_pitch + cust_loc];
        float drop_time = time;
        if (out_drop_time) *out_drop_time = drop_time;

        // Continue through suffix: travel from customer to successor, then walk rest
        if (drop_pos < rc.len) {
            time += data.travel_times[cust_loc * data.travel_pitch + succ_loc];
        }

        // Scan suffix from drop_pos onward (operations shift by the detour delay)
        int loc = (drop_pos < rc.len) ? succ_loc : cust_loc;
        int inv = rc.pfx_inv[drop_pos] - 1;  // we just dropped

        for (int i = drop_pos; i < rc.len; i++) {
            OperationID op = sol.route_ops[agent][i];
            int c = vrp_getCustomer(op);
            int type = vrp_getOpType(op);

            if (i > drop_pos) {
                float travel = data.travel_times[loc * data.travel_pitch + (c + 1)];
                time += travel;
            }

            if (type == OP_DROP_OFF) {
                if (inv <= 0) return FLT_MAX;
                inv--;
            } else {
                float ready = sol.pickup_ready_time[c];
                time = fmaxf(time, ready);
                if (inv >= data.resources_per_agent) return FLT_MAX;
                inv++;
            }
            loc = c + 1;
        }

        // Return to depot
        time += data.travel_times[loc * data.travel_pitch + 0];
        return time;
    }

    // Evaluate completion for route 'agent' with a PICK inserted at pick_pos.
    // pickup_ready is when the item becomes available.
    __device__ static float evalPickInsertion(
        const RouteCache& rc, const Solution& sol, const ProblemData& data,
        int agent, int customer, int pick_pos, float pickup_ready) {

        if (rc.pfx_inv[pick_pos] >= data.resources_per_agent) return FLT_MAX;

        int pred_loc = rc.pfx_loc[pick_pos];
        int cust_loc = customer + 1;

        float time = rc.pfx_time[pick_pos];
        time += data.travel_times[pred_loc * data.travel_pitch + cust_loc];
        time = fmaxf(time, pickup_ready);

        int succ_loc = (pick_pos < rc.len) ?
            vrp_getCustomer(sol.route_ops[agent][pick_pos]) + 1 : 0;

        if (pick_pos < rc.len) {
            time += data.travel_times[cust_loc * data.travel_pitch + succ_loc];
        }

        int loc = (pick_pos < rc.len) ? succ_loc : cust_loc;
        int inv = rc.pfx_inv[pick_pos] + 1;

        for (int i = pick_pos; i < rc.len; i++) {
            OperationID op = sol.route_ops[agent][i];
            int c = vrp_getCustomer(op);
            int type = vrp_getOpType(op);

            if (i > pick_pos) {
                float travel = data.travel_times[loc * data.travel_pitch + (c + 1)];
                time += travel;
            }

            if (type == OP_DROP_OFF) {
                if (inv <= 0) return FLT_MAX;
                inv--;
            } else {
                float ready = sol.pickup_ready_time[c];
                time = fmaxf(time, ready);
                if (inv >= data.resources_per_agent) return FLT_MAX;
                inv++;
            }
            loc = c + 1;
        }

        time += data.travel_times[loc * data.travel_pitch + 0];
        return time;
    }

    // Evaluate completion for same-agent drop+pick insertion.
    // Uses prefix cache for the prefix up to drop_pos, then walks the suffix.
    // pick_pos is in NEW indexing (after drop insertion), so original ops between
    // drop and pick are at indices drop_pos .. drop_pos + (pick_pos - drop_pos - 2).
    __device__ static float evalDropPickSameAgent(
        const RouteCache& rc, const Solution& sol, const ProblemData& data,
        int agent, int customer, int drop_pos, int pick_pos) {

        if (rc.pfx_inv[drop_pos] <= 0) return FLT_MAX;

        int cust_loc = customer + 1;
        float time = rc.pfx_time[drop_pos];
        int loc = rc.pfx_loc[drop_pos];

        // Insert drop
        time += data.travel_times[loc * data.travel_pitch + cust_loc];
        float drop_time = time;
        float pickup_ready = drop_time + data.processing_times[customer];
        loc = cust_loc;
        int inv = rc.pfx_inv[drop_pos] - 1;

        // Number of original ops between drop and pick:
        // new positions: drop_pos(drop), drop_pos+1..pick_pos-1(original), pick_pos(pick)
        // That's (pick_pos - drop_pos - 1) original ops, starting at original index drop_pos.
        int ops_before_pick = pick_pos - drop_pos - 1;

        for (int k = 0; k < ops_before_pick && (drop_pos + k) < rc.len; k++) {
            int orig_i = drop_pos + k;
            OperationID op = sol.route_ops[agent][orig_i];
            int c = vrp_getCustomer(op);
            int type = vrp_getOpType(op);
            time += data.travel_times[loc * data.travel_pitch + (c + 1)];
            if (type == OP_DROP_OFF) {
                if (inv <= 0) return FLT_MAX;
                inv--;
            } else {
                time = fmaxf(time, sol.pickup_ready_time[c]);
                if (inv >= data.resources_per_agent) return FLT_MAX;
                inv++;
            }
            loc = c + 1;
        }

        // Insert pick
        if (inv >= data.resources_per_agent) return FLT_MAX;
        time += data.travel_times[loc * data.travel_pitch + cust_loc];
        time = fmaxf(time, pickup_ready);
        inv++;
        loc = cust_loc;

        // Remaining original ops: from original index (drop_pos + ops_before_pick) onward
        int resume = drop_pos + ops_before_pick;
        for (int i = resume; i < rc.len; i++) {
            OperationID op = sol.route_ops[agent][i];
            int c = vrp_getCustomer(op);
            int type = vrp_getOpType(op);
            time += data.travel_times[loc * data.travel_pitch + (c + 1)];
            if (type == OP_DROP_OFF) {
                if (inv <= 0) return FLT_MAX;
                inv--;
            } else {
                time = fmaxf(time, sol.pickup_ready_time[c]);
                if (inv >= data.resources_per_agent) return FLT_MAX;
                inv++;
            }
            loc = c + 1;
        }

        time += data.travel_times[loc * data.travel_pitch + 0];
        return time;
    }

    // Legacy O(L) evaluation — kept for single-thread repair (small instances)
    __device__ static float compute_agent_completion_with_insertion(
        const Solution& sol, const ProblemData& data,
        int agent, int customer, int drop_pos, int pick_pos,
        float pickup_ready, float* out_drop_time) {

        int route_len = sol.route_lengths[agent];
        float current_time = 0.0f;
        int location = 0;
        int inventory = data.resources_per_agent;
        float drop_time = 0.0f;
        int new_idx = 0;

        for (int old_idx = 0; old_idx <= route_len; old_idx++) {
            if (drop_pos >= 0 && new_idx == drop_pos) {
                float travel = data.travel_times[location * data.travel_pitch + (customer + 1)];
                current_time += travel;
                if (inventory <= 0) return FLT_MAX;
                inventory--;
                drop_time = current_time;
                location = customer + 1;
                new_idx++;
            }

            if (pick_pos >= 0 && new_idx == pick_pos) {
                float travel = data.travel_times[location * data.travel_pitch + (customer + 1)];
                current_time += travel;
                float ready = (drop_pos >= 0) ?
                    (drop_time + data.processing_times[customer]) : pickup_ready;
                current_time = fmaxf(current_time, ready);
                if (inventory >= data.resources_per_agent) return FLT_MAX;
                inventory++;
                location = customer + 1;
                new_idx++;
            }

            if (old_idx < route_len) {
                OperationID op = sol.route_ops[agent][old_idx];
                int c = vrp_getCustomer(op);
                int type = vrp_getOpType(op);
                float travel = data.travel_times[location * data.travel_pitch + (c + 1)];
                current_time += travel;
                if (type == OP_DROP_OFF) {
                    if (inventory <= 0) return FLT_MAX;
                    inventory--;
                } else {
                    if (inventory >= data.resources_per_agent) return FLT_MAX;
                    inventory++;
                }
                location = c + 1;
                new_idx++;
            }
        }

        current_time += data.travel_times[location * data.travel_pitch + 0];
        if (out_drop_time) *out_drop_time = drop_time;
        return current_time;
    }

    // Quick drop insertion feasibility (travel delta + inventory check)
    __device__ static float compute_drop_insertion_cost(
        const Solution& sol, const ProblemData& data,
        int agent, int pos, int customer) {

        int route_len = sol.route_lengths[agent];
        int inventory = data.resources_per_agent;
        for (int i = 0; i < pos; i++) {
            int type = vrp_getOpType(sol.route_ops[agent][i]);
            inventory += (type == OP_PICK_UP) ? 1 : -1;
        }
        if (inventory <= 0) return FLT_MAX;

        int pred_loc = (pos > 0) ? vrp_getCustomer(sol.route_ops[agent][pos - 1]) + 1 : 0;
        int succ_loc = (pos < route_len) ? vrp_getCustomer(sol.route_ops[agent][pos]) + 1 : 0;
        int curr_loc = customer + 1;

        float old_cost = data.travel_times[pred_loc * data.travel_pitch + succ_loc];
        float new_cost = data.travel_times[pred_loc * data.travel_pitch + curr_loc] +
                         data.travel_times[curr_loc * data.travel_pitch + succ_loc];
        return new_cost - old_cost;
    }

    // Find best insertion using prefix caches (O(A·L) suffix scans instead of O(A²·L²) full walks)
    __device__ static InsertionResult find_best_insertion(
        const Solution& sol, const ProblemData& data, int customer) {

        // Build route caches for all agents
        RouteCache caches[MAX_AGENTS];
        for (int a = 0; a < data.num_agents; a++)
            buildRouteCache(caches[a], sol, data, a);

        InsertionResult best;
        best.cost = FLT_MAX;
        best.feasible = false;
        float current_makespan = sol.objective;

        for (int da = 0; da < data.num_agents; da++) {
            const RouteCache& drc = caches[da];

            for (int dp = 0; dp <= drc.len; dp++) {
                // Check drop feasibility via cache
                if (drc.pfx_inv[dp] <= 0) continue;

                float drop_time = 0.0f;
                float new_drop_completion = evalDropInsertion(
                    drc, sol, data, da, customer, dp, &drop_time);
                if (new_drop_completion >= FLT_MAX * 0.5f) continue;

                float pickup_ready = drop_time + data.processing_times[customer];

                // Same-agent pick positions
                for (int pp = dp + 1; pp <= drc.len + 1; pp++) {
                    float new_completion = evalDropPickSameAgent(
                        drc, sol, data, da, customer, dp, pp);
                    if (new_completion >= FLT_MAX * 0.5f) continue;

                    float new_makespan = 0.0f;
                    for (int a = 0; a < data.num_agents; a++)
                        new_makespan = fmaxf(new_makespan,
                            (a == da) ? new_completion : sol.completion_times[a]);

                    float cost = new_makespan - current_makespan + 0.001f * new_completion;
                    if (cost < best.cost) {
                        best.cost = cost;
                        best.drop_agent = da;
                        best.drop_pos = dp;
                        best.pick_agent = da;
                        best.pick_pos = pp;
                        best.feasible = true;
                    }
                }

                // Cross-agent pick positions
                for (int pa = 0; pa < data.num_agents; pa++) {
                    if (pa == da) continue;
                    const RouteCache& prc = caches[pa];

                    for (int pp = 0; pp <= prc.len; pp++) {
                        float new_pick_completion = evalPickInsertion(
                            prc, sol, data, pa, customer, pp, pickup_ready);
                        if (new_pick_completion >= FLT_MAX * 0.5f) continue;

                        float new_makespan = 0.0f;
                        for (int a = 0; a < data.num_agents; a++) {
                            float comp;
                            if (a == da) comp = new_drop_completion;
                            else if (a == pa) comp = new_pick_completion;
                            else comp = sol.completion_times[a];
                            new_makespan = fmaxf(new_makespan, comp);
                        }

                        float cost = new_makespan - current_makespan +
                            0.001f * fmaxf(new_drop_completion, new_pick_completion);
                        if (cost < best.cost) {
                            best.cost = cost;
                            best.drop_agent = da;
                            best.drop_pos = dp;
                            best.pick_agent = pa;
                            best.pick_pos = pp;
                            best.feasible = true;
                        }
                    }
                }
            }
        }
        return best;
    }

    // Find best insertion with drop on a specific agent (uses caches)
    __device__ static InsertionResult find_best_insertion_for_agent(
        const Solution& sol, const ProblemData& data,
        int customer, int drop_agent) {

        RouteCache caches[MAX_AGENTS];
        for (int a = 0; a < data.num_agents; a++)
            buildRouteCache(caches[a], sol, data, a);

        InsertionResult best;
        best.cost = FLT_MAX;
        best.feasible = false;
        const RouteCache& drc = caches[drop_agent];

        for (int dp = 0; dp <= drc.len; dp++) {
            if (drc.pfx_inv[dp] <= 0) continue;

            // Same-agent picks
            for (int pp = dp + 1; pp <= drc.len + 1; pp++) {
                float comp = evalDropPickSameAgent(drc, sol, data, drop_agent, customer, dp, pp);
                if (comp >= FLT_MAX * 0.5f) continue;
                // Simple travel cost estimate
                int pred_d = drc.pfx_loc[dp];
                int succ_d = (dp < drc.len) ? vrp_getCustomer(sol.route_ops[drop_agent][dp]) + 1 : 0;
                float dcost = data.travel_times[pred_d * data.travel_pitch + (customer + 1)] +
                              data.travel_times[(customer + 1) * data.travel_pitch + succ_d] -
                              data.travel_times[pred_d * data.travel_pitch + succ_d];
                if (dcost < best.cost) {
                    best.cost = dcost;
                    best.drop_agent = drop_agent;
                    best.drop_pos = dp;
                    best.pick_agent = drop_agent;
                    best.pick_pos = pp;
                    best.feasible = true;
                }
            }

            // Cross-agent picks
            for (int pa = 0; pa < data.num_agents; pa++) {
                if (pa == drop_agent) continue;
                const RouteCache& prc = caches[pa];
                for (int pp = 0; pp <= prc.len; pp++) {
                    int pred_p = prc.pfx_loc[pp];
                    int succ_p = (pp < prc.len) ?
                        vrp_getCustomer(sol.route_ops[pa][pp]) + 1 : 0;
                    float pcost = data.travel_times[pred_p * data.travel_pitch + (customer + 1)] +
                                  data.travel_times[(customer + 1) * data.travel_pitch + succ_p] -
                                  data.travel_times[pred_p * data.travel_pitch + succ_p];

                    int pred_d = drc.pfx_loc[dp];
                    int succ_d = (dp < drc.len) ? vrp_getCustomer(sol.route_ops[drop_agent][dp]) + 1 : 0;
                    float dcost = data.travel_times[pred_d * data.travel_pitch + (customer + 1)] +
                                  data.travel_times[(customer + 1) * data.travel_pitch + succ_d] -
                                  data.travel_times[pred_d * data.travel_pitch + succ_d];

                    float total = dcost + pcost;
                    if (total < best.cost) {
                        best.cost = total;
                        best.drop_agent = drop_agent;
                        best.drop_pos = dp;
                        best.pick_agent = pa;
                        best.pick_pos = pp;
                        best.feasible = true;
                    }
                }
            }
        }
        return best;
    }

    // Update completion times after insertion (two-pass for cross-agent)
    __device__ static void update_completion_times(Solution& sol, const ProblemData& data) {
        float pickup_ready[MAX_CUSTOMERS];
        for (int c = 0; c < data.num_customers; c++) pickup_ready[c] = 0.0f;

        // Pass 1
        for (int agent = 0; agent < data.num_agents; agent++) {
            float time = 0.0f;
            int location = 0;
            for (int i = 0; i < sol.route_lengths[agent]; i++) {
                OperationID op = sol.route_ops[agent][i];
                int c = vrp_getCustomer(op);
                int type = vrp_getOpType(op);
                time += data.travel_times[location * data.travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    pickup_ready[c] = time + data.processing_times[c];
                    sol.dropoff_time[c] = time;
                    sol.pickup_ready_time[c] = pickup_ready[c];
                } else {
                    time = fmaxf(time, pickup_ready[c]);
                    sol.pickup_actual_time[c] = time;
                }
                location = c + 1;
            }
            time += data.travel_times[location * data.travel_pitch + 0];
            sol.completion_times[agent] = time;
        }

        // Pass 2 (handles cross-agent timing)
        float makespan = 0.0f;
        for (int agent = 0; agent < data.num_agents; agent++) {
            float time = 0.0f;
            int location = 0;
            for (int i = 0; i < sol.route_lengths[agent]; i++) {
                OperationID op = sol.route_ops[agent][i];
                int c = vrp_getCustomer(op);
                int type = vrp_getOpType(op);
                time += data.travel_times[location * data.travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    pickup_ready[c] = time + data.processing_times[c];
                    sol.dropoff_time[c] = time;
                    sol.pickup_ready_time[c] = pickup_ready[c];
                } else {
                    time = fmaxf(time, pickup_ready[c]);
                    sol.pickup_actual_time[c] = time;
                }
                location = c + 1;
            }
            time += data.travel_times[location * data.travel_pitch + 0];
            sol.completion_times[agent] = time;
            makespan = fmaxf(makespan, time);
        }
        sol.objective = makespan;
    }

    // ========================================================================
    // DEVICE FUNCTIONS: CUSTOM REPAIR OPERATORS
    // ========================================================================

    __device__ static void repair_greedy(Solution& sol, const int* removed,
                                          int num_removed, const ProblemData& data) {
        int pending[MAX_CUSTOMERS];
        int num_pending = num_removed;
        for (int i = 0; i < num_removed; i++) pending[i] = removed[i];

        while (num_pending > 0) {
            int best_idx = -1;
            InsertionResult best_result;
            best_result.cost = FLT_MAX;

            for (int i = 0; i < num_pending; i++) {
                InsertionResult result = find_best_insertion(sol, data, pending[i]);
                if (result.feasible && result.cost < best_result.cost) {
                    best_result = result;
                    best_idx = i;
                }
            }

            if (best_idx < 0) break;

            insert_customer(sol, pending[best_idx],
                           best_result.drop_agent, best_result.drop_pos,
                           best_result.pick_agent, best_result.pick_pos, data);
            update_completion_times(sol, data);

            pending[best_idx] = pending[num_pending - 1];
            num_pending--;
        }
    }

    __device__ static void repair_regret_k(Solution& sol, const int* removed,
                                            int num_removed, int k,
                                            const ProblemData& data) {
        int pending[MAX_CUSTOMERS];
        int num_pending = num_removed;
        for (int i = 0; i < num_removed; i++) pending[i] = removed[i];

        while (num_pending > 0) {
            int best_idx = -1;
            float best_regret = -FLT_MAX;
            InsertionResult best_result;

            for (int i = 0; i < num_pending; i++) {
                int customer = pending[i];
                float costs[MAX_AGENTS];
                InsertionResult results[MAX_AGENTS];
                int num_results = 0;

                for (int da = 0; da < data.num_agents; da++) {
                    InsertionResult r = find_best_insertion_for_agent(sol, data, customer, da);
                    if (r.feasible) {
                        costs[num_results] = r.cost;
                        results[num_results] = r;
                        num_results++;
                    }
                }

                if (num_results == 0) continue;

                // Sort by cost
                for (int a = 0; a < num_results - 1; a++) {
                    for (int b = a + 1; b < num_results; b++) {
                        if (costs[b] < costs[a]) {
                            float tc = costs[a]; costs[a] = costs[b]; costs[b] = tc;
                            InsertionResult tr = results[a]; results[a] = results[b]; results[b] = tr;
                        }
                    }
                }

                float regret = 0.0f;
                int eff_k = min(k, num_results);
                for (int j = 1; j < eff_k; j++)
                    regret += costs[j] - costs[0];

                if (regret > best_regret ||
                    (regret == best_regret && costs[0] < best_result.cost)) {
                    best_regret = regret;
                    best_result = results[0];
                    best_idx = i;
                }
            }

            if (best_idx < 0) break;

            insert_customer(sol, pending[best_idx],
                           best_result.drop_agent, best_result.drop_pos,
                           best_result.pick_agent, best_result.pick_pos, data);
            update_completion_times(sol, data);

            pending[best_idx] = pending[num_pending - 1];
            num_pending--;
        }
    }

    // ========================================================================
    // DEVICE FUNCTIONS: OPERATOR DISPATCH
    // ========================================================================

    __device__ static void destroy(int op_id, Solution& sol,
                                    int* removed, int& num_removed,
                                    int removal_size,
                                    const ProblemData& data, alns::XorShift128& rng) {
        switch (op_id) {
            case 0: alns::generic_random_destroy<VRPRPDConfig>(
                        sol, removed, num_removed, removal_size, data, rng); break;
            case 1: alns::generic_worst_destroy<VRPRPDConfig>(
                        sol, removed, num_removed, removal_size, data, rng); break;
            case 2: alns::generic_shaw_destroy<VRPRPDConfig>(
                        sol, removed, num_removed, removal_size, data, rng); break;
            case 3: alns::generic_cluster_destroy<VRPRPDConfig>(
                        sol, removed, num_removed, removal_size, data, rng); break;
            case 4: destroy_route(sol, removed, num_removed, removal_size, data, rng); break;
            case 5: destroy_critical_path(sol, removed, num_removed, removal_size, data, rng); break;
            default: alns::generic_random_destroy<VRPRPDConfig>(
                         sol, removed, num_removed, removal_size, data, rng); break;
        }
    }

    __device__ static void repair(int op_id, Solution& sol,
                                   const int* removed, int num_removed,
                                   const ProblemData& data, alns::XorShift128& rng) {
        switch (op_id) {
            case 0: repair_greedy(sol, removed, num_removed, data); break;
            case 1: repair_regret_k(sol, removed, num_removed, 2, data); break;
            case 2: repair_regret_k(sol, removed, num_removed, 3, data); break;
            case 3: repair_regret_k(sol, removed, num_removed, data.num_agents, data); break;
        }
    }

    // ========================================================================
    // PARALLEL REPAIR — uses all threads in the block
    //
    // The bottleneck in repair is find_best_insertion which has O(A²·L²)
    // complexity per customer (A agents, L route length). For large instances
    // (N>200) this makes single-thread repair infeasible on GPU.
    //
    // Strategy: enumerate all (drop_agent, drop_pos) pairs as a flat index,
    // distribute across threads. Each thread finds the best pick position
    // for its assigned drop positions, then we block-reduce to find the
    // overall best insertion.
    // ========================================================================

    // Parallel version of find_best_insertion using prefix caches.
    // Each thread handles a subset of (drop_agent, drop_pos) pairs.
    // Suffix scans start from the prefix cache instead of walking from position 0.
    //
    // Route caches are built in shared memory by thread 0 to avoid
    // per-thread local memory explosion (MAX_AGENTS * RouteCache = 197KB/thread).
    __device__ static InsertionResult find_best_insertion_parallel(
        const Solution& sol, const ProblemData& data, int customer,
        int tid, int block_size, float* shared_mem) {

        float* s_costs = shared_mem;
        int* s_results = reinterpret_cast<int*>(shared_mem + block_size);

        // Build route caches in per-thread local memory
        RouteCache caches[MAX_CACHED_AGENTS];
        int num_agents = min(data.num_agents, (int)MAX_CACHED_AGENTS);
        for (int a = 0; a < num_agents; a++)
            buildRouteCache(caches[a], sol, data, a);

        float my_best_cost = FLT_MAX;
        int my_drop_agent = -1, my_drop_pos = -1;
        int my_pick_agent = -1, my_pick_pos = -1;
        float current_makespan = sol.objective;

        // Enumerate all (drop_agent, drop_pos) pairs as a flat index
        int total_drop_slots = 0;
        for (int a = 0; a < num_agents; a++)
            total_drop_slots += sol.route_lengths[a] + 1;

        // Each thread handles a subset of drop slots
        for (int flat = tid; flat < total_drop_slots; flat += block_size) {
            int da = 0, dp = flat;
            for (int a = 0; a < num_agents; a++) {
                int slots = sol.route_lengths[a] + 1;
                if (dp < slots) { da = a; break; }
                dp -= slots;
            }

            const RouteCache& drc = caches[da];
            if (drc.pfx_inv[dp] <= 0) continue;

            // Prefix-cache accelerated drop evaluation
            float drop_time = 0.0f;
            float new_drop_completion = evalDropInsertion(
                drc, sol, data, da, customer, dp, &drop_time);
            if (new_drop_completion >= FLT_MAX * 0.5f) continue;

            float pickup_ready = drop_time + data.processing_times[customer];

            // Same-agent pick: uses prefix cache + suffix walk from drop_pos
            for (int pp = dp + 1; pp <= drc.len + 1; pp++) {
                float new_completion = evalDropPickSameAgent(
                    drc, sol, data, da, customer, dp, pp);
                if (new_completion >= FLT_MAX * 0.5f) continue;

                float new_makespan = 0.0f;
                for (int a = 0; a < num_agents; a++)
                    new_makespan = fmaxf(new_makespan,
                        (a == da) ? new_completion : sol.completion_times[a]);

                float cost = new_makespan - current_makespan + 0.001f * new_completion;
                if (cost < my_best_cost) {
                    my_best_cost = cost;
                    my_drop_agent = da; my_drop_pos = dp;
                    my_pick_agent = da; my_pick_pos = pp;
                }
            }

            // Cross-agent pick: prefix-cache accelerated
            for (int pa = 0; pa < num_agents; pa++) {
                if (pa == da) continue;
                const RouteCache& prc = caches[pa];

                for (int pp = 0; pp <= prc.len; pp++) {
                    float new_pick_completion = evalPickInsertion(
                        prc, sol, data, pa, customer, pp, pickup_ready);
                    if (new_pick_completion >= FLT_MAX * 0.5f) continue;

                    float new_makespan = 0.0f;
                    for (int a = 0; a < num_agents; a++) {
                        float comp;
                        if (a == da) comp = new_drop_completion;
                        else if (a == pa) comp = new_pick_completion;
                        else comp = sol.completion_times[a];
                        new_makespan = fmaxf(new_makespan, comp);
                    }

                    float cost = new_makespan - current_makespan +
                        0.001f * fmaxf(new_drop_completion, new_pick_completion);
                    if (cost < my_best_cost) {
                        my_best_cost = cost;
                        my_drop_agent = da; my_drop_pos = dp;
                        my_pick_agent = pa; my_pick_pos = pp;
                    }
                }
            }
        }

        // Block-wide min reduction
        s_costs[tid] = my_best_cost;
        s_results[tid * 4 + 0] = my_drop_agent;
        s_results[tid * 4 + 1] = my_drop_pos;
        s_results[tid * 4 + 2] = my_pick_agent;
        s_results[tid * 4 + 3] = my_pick_pos;
        __syncthreads();

        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride && s_costs[tid + stride] < s_costs[tid]) {
                s_costs[tid] = s_costs[tid + stride];
                s_results[tid * 4 + 0] = s_results[(tid + stride) * 4 + 0];
                s_results[tid * 4 + 1] = s_results[(tid + stride) * 4 + 1];
                s_results[tid * 4 + 2] = s_results[(tid + stride) * 4 + 2];
                s_results[tid * 4 + 3] = s_results[(tid + stride) * 4 + 3];
            }
            __syncthreads();
        }

        InsertionResult result;
        result.cost = s_costs[0];
        result.drop_agent = s_results[0];
        result.drop_pos = s_results[1];
        result.pick_agent = s_results[2];
        result.pick_pos = s_results[3];
        result.feasible = (result.cost < FLT_MAX * 0.5f);
        return result;
    }

    __device__ static void repair_greedy_parallel(Solution& sol, const int* removed,
                                                   int num_removed, const ProblemData& data,
                                                   int tid, int block_size, float* shared_mem) {
        __shared__ int s_pending[MAX_CUSTOMERS];
        __shared__ int s_num_pending;
        __shared__ int s_best_idx;
        __shared__ InsertionResult s_best_result;

        if (tid == 0) {
            s_num_pending = num_removed;
            for (int i = 0; i < num_removed; i++) s_pending[i] = removed[i];
        }
        __syncthreads();

        while (s_num_pending > 0) {
            // Find best insertion across all pending customers
            float best_cost = FLT_MAX;
            int best_idx = -1;
            InsertionResult best_result;

            for (int i = 0; i < s_num_pending; i++) {
                InsertionResult result = find_best_insertion_parallel(
                    sol, data, s_pending[i], tid, block_size, shared_mem);
                // After reduction, all threads have the same result
                if (result.feasible && result.cost < best_cost) {
                    best_cost = result.cost;
                    best_result = result;
                    best_idx = i;
                }
            }

            if (tid == 0) {
                s_best_idx = best_idx;
                s_best_result = best_result;
            }
            __syncthreads();

            if (s_best_idx < 0) break;

            // Thread 0 applies the insertion (modifies solution)
            if (tid == 0) {
                insert_customer(sol, s_pending[s_best_idx],
                               s_best_result.drop_agent, s_best_result.drop_pos,
                               s_best_result.pick_agent, s_best_result.pick_pos, data);
                update_completion_times(sol, data);
                s_pending[s_best_idx] = s_pending[s_num_pending - 1];
                s_num_pending--;
            }
            __syncthreads();
        }
    }

    __device__ static void repair_regret_k_parallel(Solution& sol, const int* removed,
                                                     int num_removed, int k,
                                                     const ProblemData& data,
                                                     int tid, int block_size, float* shared_mem) {
        // For regret-k, we need per-agent costs. Use parallel insertion search
        // but with regret scoring. For simplicity, use greedy parallel for now
        // since the main bottleneck is the insertion search.
        repair_greedy_parallel(sol, removed, num_removed, data, tid, block_size, shared_mem);
    }

    __device__ static void repair_parallel(int op_id, Solution& sol,
                                            const int* removed, int num_removed,
                                            const ProblemData& data,
                                            alns::XorShift128& rng,
                                            int tid, int block_size, float* shared_mem) {
        switch (op_id) {
            case 0: repair_greedy_parallel(sol, removed, num_removed, data,
                                            tid, block_size, shared_mem); break;
            case 1: repair_regret_k_parallel(sol, removed, num_removed, 2, data,
                                              tid, block_size, shared_mem); break;
            case 2: repair_regret_k_parallel(sol, removed, num_removed, 3, data,
                                              tid, block_size, shared_mem); break;
            case 3: repair_regret_k_parallel(sol, removed, num_removed, data.num_agents, data,
                                              tid, block_size, shared_mem); break;
        }
    }

    // ========================================================================
    // HOST FUNCTIONS
    // ========================================================================

    static ProblemData load_problem(const std::string& distance_path,
                                    const std::string& processing_path,
                                    int num_agents, int resources_per_agent) {
        ProblemData data;

        // Load distance matrix
        std::ifstream dfile(distance_path);
        if (!dfile.is_open())
            throw std::runtime_error("Cannot open: " + distance_path);

        std::vector<std::vector<float>> rows;
        std::string line;
        while (std::getline(dfile, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<float> row;
            std::stringstream ss(line);
            std::string val;
            while (std::getline(ss, val, ',')) {
                size_t s = val.find_first_not_of(" \t\r\n");
                size_t e = val.find_last_not_of(" \t\r\n");
                if (s != std::string::npos) row.push_back(std::stof(val.substr(s, e - s + 1)));
            }
            if (!row.empty()) rows.push_back(row);
        }
        dfile.close();

        int matrix_size = rows.size();
        data.num_customers = matrix_size - 1;
        data.num_agents = num_agents;
        data.resources_per_agent = resources_per_agent;
        data.num_locations = matrix_size;
        data.travel_pitch = matrix_size;

        data.travel_times = new float[matrix_size * matrix_size];
        data.max_travel_time = 0;
        for (int i = 0; i < matrix_size; i++) {
            for (int j = 0; j < matrix_size; j++) {
                float v = rows[i][j];
                data.travel_times[i * matrix_size + j] = v;
                data.max_travel_time = std::max(data.max_travel_time, v);
            }
        }

        // Load processing times
        data.processing_times = new float[data.num_customers];
        for (int c = 0; c < data.num_customers; c++) data.processing_times[c] = 0.0f;

        std::ifstream pfile(processing_path);
        if (pfile.is_open()) {
            bool header_skipped = false;
            while (std::getline(pfile, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::stringstream ss(line);
                std::string id_str, pt_str;
                if (!std::getline(ss, id_str, ',')) continue;
                if (!std::getline(ss, pt_str, ',')) continue;

                if (!header_skipped) {
                    try { std::stoi(id_str); } catch (...) { header_skipped = true; continue; }
                    header_skipped = true;
                }

                int cid = std::stoi(id_str);
                float pt = std::stof(pt_str);
                if (cid >= 1 && cid <= data.num_customers)
                    data.processing_times[cid - 1] = pt;
            }
            pfile.close();
        }

        std::cout << "VRP-RPD Problem: " << data.num_customers << " customers, "
                  << data.num_agents << " agents, "
                  << data.resources_per_agent << " resources/agent" << std::endl;

        return data;
    }

    // Single-argument load_problem (distance matrix only, no processing times)
    static ProblemData load_problem(const std::string& path) {
        // Default: 5 agents, 2 resources, no processing times
        ProblemData data;

        std::ifstream file(path);
        if (!file.is_open()) throw std::runtime_error("Cannot open: " + path);

        std::vector<std::vector<float>> rows;
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<float> row;
            std::stringstream ss(line);
            std::string val;
            while (std::getline(ss, val, ',')) {
                size_t s = val.find_first_not_of(" \t\r\n");
                size_t e = val.find_last_not_of(" \t\r\n");
                if (s != std::string::npos) row.push_back(std::stof(val.substr(s, e - s + 1)));
            }
            if (!row.empty()) rows.push_back(row);
        }
        file.close();

        int matrix_size = rows.size();
        data.num_customers = matrix_size - 1;
        data.num_agents = 5;
        data.resources_per_agent = 2;
        data.num_locations = matrix_size;
        data.travel_pitch = matrix_size;

        data.travel_times = new float[matrix_size * matrix_size];
        data.max_travel_time = 0;
        for (int i = 0; i < matrix_size; i++) {
            for (int j = 0; j < matrix_size; j++) {
                float v = rows[i][j];
                data.travel_times[i * matrix_size + j] = v;
                data.max_travel_time = std::max(data.max_travel_time, v);
            }
        }

        data.processing_times = new float[data.num_customers];
        for (int c = 0; c < data.num_customers; c++) data.processing_times[c] = 0.0f;

        return data;
    }

    static void upload_problem_data(const ProblemData& host_data, ProblemData** d_data) {
        ProblemData h_copy = host_data;
        size_t matrix_size = host_data.num_locations * host_data.num_locations * sizeof(float);
        size_t proc_size = host_data.num_customers * sizeof(float);

        ALNS_CUDA_CHECK(cudaMalloc(&h_copy.travel_times, matrix_size));
        ALNS_CUDA_CHECK(cudaMemcpy(h_copy.travel_times, host_data.travel_times,
                                    matrix_size, cudaMemcpyHostToDevice));

        ALNS_CUDA_CHECK(cudaMalloc(&h_copy.processing_times, proc_size));
        ALNS_CUDA_CHECK(cudaMemcpy(h_copy.processing_times, host_data.processing_times,
                                    proc_size, cudaMemcpyHostToDevice));

        ALNS_CUDA_CHECK(cudaMalloc(d_data, sizeof(ProblemData)));
        ALNS_CUDA_CHECK(cudaMemcpy(*d_data, &h_copy, sizeof(ProblemData), cudaMemcpyHostToDevice));
    }

    static HostSolution create_initial_solution(const ProblemData& data) {
        const int N = data.num_customers;
        const int M = data.num_agents;
        const int K = data.resources_per_agent;

        HostSolution sol;
        sol.routes.resize(M);
        for (int a = 0; a < M; a++) sol.routes[a].agent_id = a;

        // Geographic sectoring via pseudo-angles
        struct CInfo { int id; float angle; };
        std::vector<CInfo> sorted(N);

        // Find reference customers
        int ref1 = 0, ref2 = 0;
        float md1 = 0, md2 = 0;
        for (int c = 0; c < N; c++) {
            float d = data.travel_times[0 * data.travel_pitch + (c + 1)];
            if (d > md1) { md2 = md1; ref2 = ref1; md1 = d; ref1 = c; }
            else if (d > md2) { md2 = d; ref2 = c; }
        }

        for (int c = 0; c < N; c++) {
            float d_depot = data.travel_times[0 * data.travel_pitch + (c + 1)];
            float d_ref1 = data.travel_times[(ref1 + 1) * data.travel_pitch + (c + 1)];
            float d_ref2 = data.travel_times[(ref2 + 1) * data.travel_pitch + (c + 1)];
            float x = (d_ref1 - d_ref2) / (md1 + 1.0f);
            float y = (d_depot - (d_ref1 + d_ref2) / 2.0f) / (md1 + 1.0f);
            sorted[c].id = c;
            sorted[c].angle = std::atan2(y, x);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const CInfo& a, const CInfo& b) { return a.angle < b.angle; });

        // Assign to agents
        std::vector<std::vector<int>> agent_custs(M);
        int per_agent = (N + M - 1) / M;
        for (int i = 0; i < N; i++)
            agent_custs[std::min(i / per_agent, M - 1)].push_back(sorted[i].id);

        // Build routes with nearest-neighbor + interleaved D/P
        float makespan = 0;
        float total_travel = 0;
        for (int a = 0; a < M; a++) {
            auto& custs = agent_custs[a];
            if (custs.empty()) { sol.routes[a].completion_time = 0; continue; }

            std::set<int> unvisited(custs.begin(), custs.end());
            std::vector<std::pair<float, int>> pending_picks;
            int location = 0;
            float time = 0;
            int inventory = K;

            while (!unvisited.empty() || !pending_picks.empty()) {
                int best_c = -1;
                int best_op = -1;
                float best_cost = FLT_MAX;
                float best_arrival = 0;

                if (inventory > 0 && !unvisited.empty()) {
                    for (int c : unvisited) {
                        float t = data.travel_times[location * data.travel_pitch + (c + 1)];
                        if (t < best_cost) {
                            best_cost = t; best_c = c; best_op = 0;
                            best_arrival = time + t;
                        }
                    }
                }

                if (inventory < K && !pending_picks.empty()) {
                    for (auto& p : pending_picks) {
                        float t = data.travel_times[location * data.travel_pitch + (p.second + 1)];
                        float arr = time + t;
                        float wait = std::max(0.0f, p.first - arr);
                        if (t + wait < best_cost) {
                            best_cost = t + wait; best_c = p.second; best_op = 1;
                            best_arrival = std::max(arr, p.first);
                        }
                    }
                }

                if (inventory == 0 && !pending_picks.empty() && best_op != 1) {
                    float min_ready = FLT_MAX;
                    int bp = -1;
                    for (size_t i = 0; i < pending_picks.size(); i++) {
                        if (pending_picks[i].first < min_ready) {
                            min_ready = pending_picks[i].first; bp = i;
                        }
                    }
                    if (bp >= 0) {
                        best_c = pending_picks[bp].second; best_op = 1;
                        float t = data.travel_times[location * data.travel_pitch + (best_c + 1)];
                        best_arrival = std::max(time + t, pending_picks[bp].first);
                    }
                }

                if (best_c < 0) break;

                Operation op;
                op.customer = best_c;
                op.type = best_op;
                op.scheduled_time = best_arrival;
                total_travel += data.travel_times[location * data.travel_pitch + (best_c + 1)];
                time = best_arrival;
                location = best_c + 1;

                if (best_op == 0) {
                    unvisited.erase(best_c);
                    inventory--;
                    pending_picks.push_back({time + data.processing_times[best_c], best_c});
                } else {
                    for (auto it = pending_picks.begin(); it != pending_picks.end(); ++it) {
                        if (it->second == best_c) { pending_picks.erase(it); break; }
                    }
                    inventory++;
                }
                sol.routes[a].operations.push_back(op);
            }

            if (location != 0) {
                float t = data.travel_times[location * data.travel_pitch + 0];
                time += t;
                total_travel += t;
            }
            sol.routes[a].completion_time = time;
            makespan = std::max(makespan, time);
        }

        sol.makespan = makespan;
        sol.total_travel_time = total_travel;
        sol.is_feasible = true;
        return sol;
    }

    static float host_evaluate(const HostSolution& sol, const ProblemData& data) {
        return sol.makespan;
    }

    static Solution to_device_solution(const HostSolution& host, const ProblemData& data) {
        Solution sol;
        std::memset(&sol, 0, sizeof(Solution));

        for (int c = 0; c < data.num_customers; c++) {
            sol.dropoff_agent[c] = -1;
            sol.pickup_agent[c] = -1;
            sol.dropoff_position[c] = -1;
            sol.pickup_position[c] = -1;
        }

        for (const auto& route : host.routes) {
            int agent = route.agent_id;
            int pos = 0;
            for (const auto& op : route.operations) {
                sol.route_ops[agent][pos] = vrp_makeOperationID(op.customer, op.type, agent);
                if (op.type == 0) {
                    sol.dropoff_agent[op.customer] = agent;
                    sol.dropoff_position[op.customer] = pos;
                    sol.dropoff_time[op.customer] = op.scheduled_time;
                    sol.pickup_ready_time[op.customer] =
                        op.scheduled_time + data.processing_times[op.customer];
                } else {
                    sol.pickup_agent[op.customer] = agent;
                    sol.pickup_position[op.customer] = pos;
                    sol.pickup_actual_time[op.customer] = op.scheduled_time;
                }
                pos++;
            }
            sol.route_lengths[agent] = pos;
            sol.completion_times[agent] = route.completion_time;
        }

        sol.objective = host.makespan;
        sol.total_travel_time = host.total_travel_time;
        sol.feasibility_flags = host.is_feasible ? 0 : 1;
        return sol;
    }

    static HostSolution from_device_solution(const Solution& sol, const ProblemData& data) {
        HostSolution host;
        host.routes.resize(data.num_agents);
        host.makespan = sol.objective;
        host.total_travel_time = sol.total_travel_time;
        host.is_feasible = (sol.feasibility_flags == 0);

        for (int agent = 0; agent < data.num_agents; agent++) {
            host.routes[agent].agent_id = agent;
            host.routes[agent].completion_time = sol.completion_times[agent];
            for (int i = 0; i < sol.route_lengths[agent]; i++) {
                OperationID op_id = sol.route_ops[agent][i];
                Operation op;
                op.customer = vrp_getCustomer(op_id);
                op.type = vrp_getOpType(op_id);
                op.scheduled_time = (op.type == 0) ?
                    sol.dropoff_time[op.customer] : sol.pickup_actual_time[op.customer];
                host.routes[agent].operations.push_back(op);
            }
        }
        return host;
    }

    static void output_solution(const HostSolution& sol, const ProblemData& data,
                                const std::string& path) {
        std::ofstream file(path);
        file << "{\n";
        file << "  \"problem\": {\n";
        file << "    \"num_customers\": " << data.num_customers << ",\n";
        file << "    \"num_agents\": " << data.num_agents << ",\n";
        file << "    \"resources_per_agent\": " << data.resources_per_agent << "\n";
        file << "  },\n";
        file << "  \"makespan\": " << sol.makespan << ",\n";
        file << "  \"total_travel_time\": " << sol.total_travel_time << ",\n";
        file << "  \"routes\": [\n";
        for (size_t a = 0; a < sol.routes.size(); a++) {
            const auto& route = sol.routes[a];
            file << "    {\n";
            file << "      \"agent\": " << route.agent_id << ",\n";
            file << "      \"completion_time\": " << route.completion_time << ",\n";
            file << "      \"operations\": [";
            for (size_t i = 0; i < route.operations.size(); i++) {
                if (i > 0) file << ", ";
                file << "{\"customer\": " << (route.operations[i].customer + 1)
                     << ", \"type\": \"" << (route.operations[i].type == 0 ? "D" : "P")
                     << "\", \"time\": " << route.operations[i].scheduled_time << "}";
            }
            file << "]\n";
            file << "    }" << (a < sol.routes.size() - 1 ? "," : "") << "\n";
        }
        file << "  ]\n";
        file << "}\n";
        file.close();
    }
};
