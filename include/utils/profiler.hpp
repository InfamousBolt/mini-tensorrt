#pragma once

#include "utils/timer.hpp"
#include <string>
#include <map>
#include <vector>

namespace mini_tensorrt {
namespace utils {

struct ProfileEntry {
    std::string name;
    double total_time_ms;
    size_t count;
    double avg_time_ms;
    double min_time_ms;
    double max_time_ms;
};

class Profiler {
public:
    static Profiler& instance();

    void start(const std::string& name);
    void stop(const std::string& name);

    void reset();
    void reset(const std::string& name);

    ProfileEntry get_stats(const std::string& name) const;
    std::vector<ProfileEntry> get_all_stats() const;

    void print_summary() const;

private:
    Profiler() = default;

    struct ProfileData {
        Timer timer;
        double total_time_ms = 0.0;
        size_t count = 0;
        double min_time_ms = std::numeric_limits<double>::max();
        double max_time_ms = 0.0;
    };

    std::map<std::string, ProfileData> profiles_;
};

class ScopedProfile {
public:
    explicit ScopedProfile(const std::string& name);
    ~ScopedProfile();

private:
    std::string name_;
};

} // namespace utils
} // namespace mini_tensorrt
