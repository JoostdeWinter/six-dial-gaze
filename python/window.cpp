// Simulate the shared six-dial model with a gaze-contingent window.
// The Python driver supplies pointer cues and aggregate model parameters.
// Only the dial currently inside the simulated window can yield new readings.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {
constexpr int dials = 6;
constexpr int response_delay = 9;      // 180 ms at 50 Hz
constexpr int velocity_window = 5;     // 100 ms of continuous visibility
constexpr int history_lag = 9;         // compare velocities 180 ms apart
constexpr int memory_size = 25;

using Row = std::array<double, dials>;
using Counts = std::array<int, dials>;

struct Weights {
    double motion, threshold, centre, pace, distance;
};

struct Reading {
    double activity, hold;
};

struct Cues {
    Reading with_history, speed_only;

    // At onset the first reading extends backward. After a gaze shift,
    // a velocity change requires two complete windows on this dial.
    Reading visible(int sample, int start) const {
        const bool history = start == 0 || sample - start >= velocity_window + history_lag;
        return history ? with_history : speed_only;
    }
};

struct Memory {
    std::array<double, memory_size> values{};
    int count = 0;
    double sum = 0;

    void add(double activity) {
        double& slot = values[count % memory_size];
        sum += activity - slot;
        slot = activity;
        ++count;
    }

    double recall() const {
        return count == 0 ? 0.0 : 0.5 * sum / std::min(count, memory_size);
    }
};

struct Frame {
    std::array<Cues, dials> cues;
    Counts watching{};
    Counts arrivals{};
};

double uniform(std::mt19937_64& generator) {
    // Use the top 53 bits so the conversion is independent of the C++ library.
    return static_cast<double>(generator() >> 11) / 9007199254740992.0;
}

int destination(int source, double activity, const Row& recalled,
                const Row& separation, const Weights& weights, double draw) {
    Row chances{};
    const double cost = weights.distance * std::exp(-activity);
    double total = 0;
    for (int j = 0; j < dials; ++j) {
        if (j == source) continue;
        const double position = j % 3 == 1 ? weights.centre : 0.0;
        chances[j] = std::exp(weights.motion * recalled[j] + position - cost * separation[j]);
        total += chances[j];
    }

    double remaining = draw * total;
    int last = -1;
    for (int j = 0; j < dials; ++j) {
        if (j == source) continue;
        last = j;
        if (remaining < chances[j]) return j;
        remaining -= chances[j];
    }
    return last;  // Rounding at the upper boundary.
}

void simulate(std::vector<Frame>& frames, const Weights& weights,
              const std::array<Row, dials>& separation, int source, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::array<Memory, dials> memory{};
    const int length = static_cast<int>(frames.size());
    int start = 0;

    while (start < length) {
        ++frames[start].arrivals[source];
        Row recalled{};
        double others = 0;
        for (int j = 0; j < dials; ++j) {
            if (j == source) continue;
            recalled[j] = memory[j].recall();
            others += recalled[j];
        }

        // At later visits velocity can first be measured after 100 ms.
        const int first = start + (start == 0 ? 0 : velocity_window);
        const int earliest_exit = first + response_delay;
        int end = earliest_exit;
        double activity = 0;
        for (; end < length; ++end) {
            const int sample = end - response_delay;
            const Reading cue = frames[sample].cues[source].visible(sample, start);
            activity = cue.activity;
            const double contrast = activity - (activity + others) / dials;
            const double score = weights.threshold * cue.hold
                               + 0.5 * weights.motion * contrast - weights.pace;
            const double ready = std::min(1.0, 0.2 * (end - earliest_exit + 1));
            if (uniform(generator) < ready / (1.0 + std::exp(score))) break;
        }
        for (int t = start; t < std::min(end, length); ++t) {
            ++frames[t].watching[source];
        }
        if (end >= length) return;

        const int next = destination(source, activity, recalled, separation[source],
                                     weights, uniform(generator));
        // Update memory only after the decision. These samples will be
        // available by the next possible decision, including the response lag.
        for (int t = first; t < end; ++t) {
            memory[source].add(frames[t].cues[source].visible(t, start).activity);
        }
        source = next;
        start = end;
    }
}
}  // namespace

int main() {
    // Text protocol shared with window.py. The output contains aggregate
    // counts only, one row per time step in screen order.
    int length, paths, batches;
    Weights weights{};
    if (!(std::cin >> length >> paths >> batches >> weights.motion >> weights.threshold
          >> weights.centre >> weights.pace >> weights.distance)) return 1;
    if (length <= 0 || paths <= 0 || batches <= 0 || paths % dials != 0) return 1;

    std::vector<std::uint64_t> seeds(batches);
    for (auto& seed : seeds) std::cin >> seed;
    std::array<Row, dials> separation{};
    for (Row& row : separation) {
        for (double& value : row) std::cin >> value;
    }
    std::vector<Frame> frames(length);
    for (Frame& frame : frames) {
        for (Cues& cue : frame.cues) {
            std::cin >> cue.with_history.activity >> cue.with_history.hold
                     >> cue.speed_only.activity >> cue.speed_only.hold;
        }
    }
    if (!std::cin) return 1;

    for (std::uint64_t seed : seeds) {
        for (int path = 0; path < paths; ++path) {
            simulate(frames, weights, separation, path % dials, seed + 1000003ULL * path);
        }
    }
    for (const Frame& frame : frames) {
        for (int n : frame.watching) std::cout << n << ' ';
        for (int n : frame.arrivals) std::cout << n << ' ';
        std::cout << '\n';
    }
}
