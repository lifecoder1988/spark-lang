#pragma once

#include <atomic>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace spark {

enum class LogLevel : int {
    DEBUG = 0,
    INFO  = 1,
    WARN  = 2,
    ERROR = 3,
};

namespace detail {

inline std::atomic<int>& global_log_level() {
    static std::atomic<int> lvl{static_cast<int>(LogLevel::INFO)};
    return lvl;
}

inline std::atomic<int>& global_log_rank() {
    static std::atomic<int> rk{0};
    return rk;
}

inline std::mutex& global_log_mutex() {
    static std::mutex mu;
    return mu;
}

inline const char* level_str(LogLevel lvl) {
    switch (lvl) {
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO:  return "INFO";
        case LogLevel::WARN:  return "WARN";
        case LogLevel::ERROR: return "ERROR";
    }
    return "INFO";
}

inline void emit_log(LogLevel lvl, const std::string& msg) {
    std::time_t now = std::time(nullptr);
    struct tm utc{};
    gmtime_r(&now, &utc);
    char ts[80];
    std::snprintf(ts, sizeof(ts), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                  utc.tm_hour, utc.tm_min, utc.tm_sec);
    const int rk = global_log_rank().load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(global_log_mutex());
    std::ostream& os = (static_cast<int>(lvl) >= static_cast<int>(LogLevel::WARN)) ? std::cerr : std::cout;
    os << "[" << ts << "][R" << rk << "][" << level_str(lvl) << "] " << msg << "\n" << std::flush;
}

}  // namespace detail

inline void set_log_level(LogLevel lvl) {
    detail::global_log_level().store(static_cast<int>(lvl), std::memory_order_relaxed);
}

inline LogLevel get_log_level() {
    return static_cast<LogLevel>(detail::global_log_level().load(std::memory_order_relaxed));
}

inline void set_log_rank(int rank) {
    detail::global_log_rank().store(rank, std::memory_order_relaxed);
}

inline LogLevel parse_log_level(std::string_view s) {
    if (s == "debug" || s == "DEBUG") return LogLevel::DEBUG;
    if (s == "warn" || s == "WARN" || s == "warning" || s == "WARNING") return LogLevel::WARN;
    if (s == "error" || s == "ERROR") return LogLevel::ERROR;
    return LogLevel::INFO;
}

#define SPARK_LOG_AT(lvl, expr)                                                       \
    do {                                                                              \
        if (static_cast<int>(lvl) >= static_cast<int>(::spark::get_log_level())) {    \
            std::ostringstream _spark_log_oss;                                        \
            _spark_log_oss << expr;                                                   \
            ::spark::detail::emit_log((lvl), _spark_log_oss.str());                   \
        }                                                                             \
    } while (0)

#define SPARK_LOG_DEBUG(expr) SPARK_LOG_AT(::spark::LogLevel::DEBUG, expr)
#define SPARK_LOG_INFO(expr)  SPARK_LOG_AT(::spark::LogLevel::INFO, expr)
#define SPARK_LOG_WARN(expr)  SPARK_LOG_AT(::spark::LogLevel::WARN, expr)
#define SPARK_LOG_ERROR(expr) SPARK_LOG_AT(::spark::LogLevel::ERROR, expr)

}  // namespace spark
