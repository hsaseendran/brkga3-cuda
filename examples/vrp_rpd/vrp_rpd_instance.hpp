#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>

namespace vrp_rpd {

struct Instance {
    std::string name;
    std::uint32_t n;              // matrix dimension (including depot)
    std::uint32_t num_customers;  // n - 1
    int num_agents;
    int resources_per_agent;
    std::vector<float> travel;     // [n x n] flattened
    std::vector<float> proc_times; // [n] processing time per customer (index 0 = depot = 0)
};

// Load NxN CSV matrix
static std::vector<float> loadCSVMatrix(const std::string& path, std::uint32_t& dim) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::fprintf(stderr, "Error: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<float> data;
    std::string line;
    dim = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            data.push_back(std::stof(token));
        }
        ++dim;
    }
    return data;
}

// Load processing times from CSV (customer_id, processing_time) or single-column
static std::vector<float> loadProcTimes(const std::string& path, std::uint32_t n) {
    std::vector<float> times(n, 0.0f);  // index 0 = depot = 0

    std::ifstream f(path);
    if (!f.is_open()) {
        std::fprintf(stderr, "Error: cannot open %s\n", path.c_str());
        std::exit(1);
    }

    std::string line;
    // Skip header if present
    std::getline(f, line);
    if (line.find("customer_id") != std::string::npos ||
        line.find("processing_time") != std::string::npos) {
        // Header found, continue reading data
    } else {
        // No header, parse first line
        std::istringstream ss(line);
        std::string token;
        std::vector<std::string> parts;
        while (std::getline(ss, token, ',')) parts.push_back(token);
        if (parts.size() >= 2) {
            int cid = std::stoi(parts[0]);
            if (cid >= 1 && cid < (int)n)
                times[cid] = std::stof(parts[1]);
        } else if (parts.size() == 1) {
            times[1] = std::stof(parts[0]);
        }
    }

    int idx = 2;  // next customer (1 already handled if no header)
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string token;
        std::vector<std::string> parts;
        while (std::getline(ss, token, ',')) parts.push_back(token);
        if (parts.size() >= 2) {
            int cid = std::stoi(parts[0]);
            if (cid >= 1 && cid < (int)n)
                times[cid] = std::stof(parts[1]);
        } else if (parts.size() == 1 && idx < (int)n) {
            times[idx++] = std::stof(parts[0]);
        }
    }

    return times;
}

// Load VRP-RPD instance
static Instance loadVRPRPD(const std::string& tt_path, const std::string& proc_path,
                            int num_agents, int resources_per_agent,
                            const std::string& name = "VRP-RPD") {
    Instance inst;
    inst.name = name;
    inst.num_agents = num_agents;
    inst.resources_per_agent = resources_per_agent;

    std::uint32_t dim = 0;
    inst.travel = loadCSVMatrix(tt_path, dim);
    inst.n = dim;
    inst.num_customers = dim - 1;

    inst.proc_times = loadProcTimes(proc_path, dim);

    std::printf("  Dimension: %u (%u customers + depot)\n", inst.n, inst.num_customers);
    std::printf("  Agents: %d, Resources/agent: %d\n", num_agents, resources_per_agent);

    return inst;
}

} // namespace vrp_rpd
