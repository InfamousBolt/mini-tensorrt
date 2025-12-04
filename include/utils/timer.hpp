#pragma once

#include <chrono>

namespace mini_tensorrt {
namespace utils {

class Timer {
public:
    Timer();

    void start();
    void stop();
    void reset();

    double elapsed_ms() const;
    double elapsed_seconds() const;

private:
    using Clock = std::chrono::high_resolution_clock;
    using TimePoint = std::chrono::time_point<Clock>;

    TimePoint start_time_;
    TimePoint end_time_;
    bool running_;
};

} // namespace utils
} // namespace mini_tensorrt
