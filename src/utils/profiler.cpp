#include "utils/profiler.hpp"
#include <iostream>
#include <iomanip>
#include <algorithm>

namespace mini_tensorrt {
namespace utils {

Profiler& Profiler::instance() {
    static Profiler profiler;
    return profiler;
}

void Profiler::start(const std::string& name) {
    profiles_[name].timer.start();
}

void Profiler::stop(const std::string& name) {
    auto it = profiles_.find(name);
    if (it == profiles_.end()) {
        return;
    }

    it->second.timer.stop();
    double elapsed = it->second.timer.elapsed_ms();

    it->second.total_time_ms += elapsed;
    it->second.count++;
    it->second.min_time_ms = std::min(it->second.min_time_ms, elapsed);
    it->second.max_time_ms = std::max(it->second.max_time_ms, elapsed);
}

void Profiler::reset() {
    profiles_.clear();
}

void Profiler::reset(const std::string& name) {
    profiles_.erase(name);
}

ProfileEntry Profiler::get_stats(const std::string& name) const {
    auto it = profiles_.find(name);
    if (it == profiles_.end()) {
        return ProfileEntry{name, 0.0, 0, 0.0, 0.0, 0.0};
    }

    const auto& data = it->second;
    double avg = data.count > 0 ? data.total_time_ms / data.count : 0.0;

    return ProfileEntry{
        name,
        data.total_time_ms,
        data.count,
        avg,
        data.min_time_ms,
        data.max_time_ms
    };
}

std::vector<ProfileEntry> Profiler::get_all_stats() const {
    std::vector<ProfileEntry> results;
    for (const auto& [name, data] : profiles_) {
        results.push_back(get_stats(name));
    }
    return results;
}

void Profiler::print_summary() const {
    std::cout << "\n=== Profiler Summary ===" << std::endl;
    std::cout << std::left << std::setw(30) << "Name"
              << std::right << std::setw(12) << "Count"
              << std::setw(15) << "Total (ms)"
              << std::setw(15) << "Avg (ms)"
              << std::setw(15) << "Min (ms)"
              << std::setw(15) << "Max (ms)" << std::endl;
    std::cout << std::string(102, '-') << std::endl;

    for (const auto& [name, data] : profiles_) {
        double avg = data.count > 0 ? data.total_time_ms / data.count : 0.0;
        std::cout << std::left << std::setw(30) << name
                  << std::right << std::setw(12) << data.count
                  << std::setw(15) << std::fixed << std::setprecision(3) << data.total_time_ms
                  << std::setw(15) << std::fixed << std::setprecision(3) << avg
                  << std::setw(15) << std::fixed << std::setprecision(3) << data.min_time_ms
                  << std::setw(15) << std::fixed << std::setprecision(3) << data.max_time_ms
                  << std::endl;
    }
    std::cout << std::string(102, '-') << std::endl;
}

ScopedProfile::ScopedProfile(const std::string& name) : name_(name) {
    Profiler::instance().start(name_);
}

ScopedProfile::~ScopedProfile() {
    Profiler::instance().stop(name_);
}

} // namespace utils
} // namespace mini_tensorrt
