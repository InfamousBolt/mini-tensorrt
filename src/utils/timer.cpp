#include "utils/timer.hpp"

namespace mini_tensorrt {
namespace utils {

Timer::Timer() : running_(false) {
    reset();
}

void Timer::start() {
    start_time_ = Clock::now();
    running_ = true;
}

void Timer::stop() {
    end_time_ = Clock::now();
    running_ = false;
}

void Timer::reset() {
    start_time_ = Clock::now();
    end_time_ = start_time_;
    running_ = false;
}

double Timer::elapsed_ms() const {
    TimePoint end = running_ ? Clock::now() : end_time_;
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start_time_);
    return duration.count() / 1000.0;
}

double Timer::elapsed_seconds() const {
    return elapsed_ms() / 1000.0;
}

} // namespace utils
} // namespace mini_tensorrt
