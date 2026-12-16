#pragma once

#include "ace/benchmark_stats.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <exception>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <chrono>
#include <ctime>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace ace::internal {

struct CampaignSyscallHooks {
    std::function<int(pid_t, pid_t)> setpgid = [](pid_t pid, pid_t group) {
        return ::setpgid(pid, group);
    };
    std::function<pid_t(pid_t)> getpgid = [](pid_t pid) { return ::getpgid(pid); };
    std::function<pid_t(pid_t, int*, int)> waitpid = [](pid_t pid, int* status, int options) {
        return ::waitpid(pid, status, options);
    };
    std::function<int(int*)> pipe = [](int* descriptors) { return ::pipe(descriptors); };
    std::function<int(pid_t, int)> kill = [](pid_t pid, int signal) {
        return ::kill(pid, signal);
    };
    std::function<ssize_t(int, void*, std::size_t)> read =
        [](int descriptor, void* buffer, std::size_t size) {
            return ::read(descriptor, buffer, size);
        };
    std::function<int(int, int, int)> fcntl =
        [](int descriptor, int command, int argument) {
            return ::fcntl(descriptor, command, argument);
        };
};

inline CampaignSyscallHooks& campaignSyscallHooks() {
    static CampaignSyscallHooks hooks;
    return hooks;
}

// Opt-in campaign primitives for benchmarks/kernel_bench.cpp (P16-B B-3).
//
// A campaign runs each measurement in its own benchmark process, one at a
// time, interleaving the two variants (A-B, B-A, A-B, ...) so that thermal and
// clock drift affect both variants equally. Every process contributes exactly
// one number to the cross-run statistics: its median GPU command interval.
// Iteration samples from different processes are never mixed.
//
// Parsing contract for the benchmark output produced by printStats():
// - required: the "GPU command interval [us] ... median=<us>" field, the
//   "Build mode: <name>", "Build type: <name>", "Commit: <sha>", "Device:",
//   "Vendor ID:", "Device ID:", and "Device type:" lines;
// - required for numeric CV: cv=<display>% and cv_full=<full-precision>%;
//   cv=N/A is legitimate for runs with fewer than two samples;
// - optional: iqr=<us>. NOISE=HIGH must agree with the full-precision CV.
// Anything else that claims a numeric field but does not parse is an error:
// the campaign stops instead of writing a fabricated row.

inline constexpr int kCampaignDefaultRuns = 5;
inline constexpr int kCampaignDefaultWarmup = 3;
inline constexpr int kCampaignDefaultIterations = 20;
inline constexpr double kCampaignThermalLimitCelsius = 65.0;
inline constexpr double kCampaignBatteryLimitCelsius = 60.0;

inline constexpr int kCampaignDefaultTimeoutSeconds = 300;
inline constexpr int kCampaignReapTimeoutMs = 5000;
inline constexpr int kCampaignDrainTimeoutMs = 2000;
inline constexpr int kCampaignPollCapMs = 1000;
inline constexpr std::size_t kCampaignDrainMaxBytesPerIteration = 1024U * 1024U;
inline constexpr int kCampaignDrainMaxTimePerIterationMs = 50;
// One attempt may retain at most 16 MiB of child output. Further bytes are
// still drained so the child cannot block on a full pipe, then discarded.
inline constexpr std::size_t kCampaignMaxOutputBytes = 16U * 1024U * 1024U;
inline constexpr const char* kCampaignOutputTruncatedMarker =
    "\n[OUTPUT TRUNCATED after 16777216 bytes]\n";

// Signal handlers only set this flag. Child termination, wait/reap, and
// evidence finalization happen in normal control flow.
inline volatile sig_atomic_t gCampaignInterrupted = 0;

inline void campaignSignalHandler(int) noexcept {
    gCampaignInterrupted = 1;
}

inline bool installCampaignSignalHandlers() {
    gCampaignInterrupted = 0;
    struct sigaction action {};
    action.sa_handler = campaignSignalHandler;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    return ::sigaction(SIGINT, &action, nullptr) == 0 &&
           ::sigaction(SIGTERM, &action, nullptr) == 0 &&
           ::sigaction(SIGHUP, &action, nullptr) == 0;
}

inline bool campaignInterrupted() noexcept {
    return gCampaignInterrupted != 0;
}

struct TelemetrySample {
    std::string timestamp;
    std::map<std::string, std::string> temperaturesC;
    std::string gpuFrequencyHz;
    std::string phase;
    int executionOrder = 0;
    std::string variant;
    int shape = 0;
    int attempt = 1;
    bool thermalAbort = false;
    std::string abortReason;
};

inline std::string csvEscape(const std::string& value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string escaped = "\"";
    for (const char character : value) {
        if (character == '"') escaped += '"';
        escaped += character;
    }
    escaped += '"';
    return escaped;
}

inline const std::vector<std::string>& thermalSensorNames() {
    static const std::vector<std::string> names{
        "cpu0-thermal", "cpu1-thermal", "cpu2-thermal", "cpu3-thermal",
        "cpu4-thermal", "cpu5-thermal", "cpu6-thermal", "cpu7-thermal",
        "cpu8-thermal", "cpu9-thermal", "cpuss0-thermal", "cpuss1-thermal",
        "gpuss0-thermal", "gpuss1-thermal", "aoss0-thermal", "aoss1-thermal",
        "ddr-thermal", "mdm-core-thermal", "mdm-dsp-thermal", "npu-thermal",
        "cwlan-thermal", "audio-thermal", "q6-hvx-thermal", "camera-thermal",
        "video-thermal",
        "pm6150-thermal", "pm6150l-thermal", "qcom_qg", "battery"};
    return names;
}

inline const std::vector<std::string>& requiredThermalSensorNames() {
    static const std::vector<std::string> names{
        "cpu0-thermal", "cpu1-thermal", "cpu2-thermal", "cpu3-thermal",
        "cpu4-thermal", "cpu5-thermal", "cpu6-thermal", "cpu7-thermal",
        "cpu8-thermal", "cpu9-thermal", "cpuss0-thermal", "cpuss1-thermal",
        "gpuss0-thermal", "gpuss1-thermal", "battery", "qcom_qg"};
    return names;
}

inline std::string utcTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch());
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
    gmtime_r(&time, &utc);
    std::ostringstream result;
    result << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.'
           << std::setw(3) << std::setfill('0')
           << (milliseconds.count() % 1000) << 'Z';
    return result.str();
}

inline bool readIntegerFile(const std::filesystem::path& path, long long& value) {
    std::ifstream input(path);
    if (!(input >> value)) return false;
    char trailing = 0;
    while (input.get(trailing)) {
        if (!std::isspace(static_cast<unsigned char>(trailing))) return false;
    }
    return input.eof();
}

inline TelemetrySample readTelemetry(const std::filesystem::path& sysfsRoot,
                                     const std::string& phase,
                                     int executionOrder = 0,
                                     const std::string& variant = {},
                                     int shape = 0,
                                     int attempt = 1) {
    TelemetrySample sample;
    sample.timestamp = utcTimestamp();
    sample.phase = phase;
    sample.executionOrder = executionOrder;
    sample.variant = variant;
    sample.shape = shape;
    sample.attempt = attempt;
    const auto thermalRoot = sysfsRoot / "class/thermal";
    const auto& sensorNames = thermalSensorNames();
    std::map<std::string, std::filesystem::path> zones;
    std::set<std::string> ambiguousTypes;
    std::error_code error;
    std::string coverageIssue;
    if (std::filesystem::exists(thermalRoot, error) && !error) {
        for (const auto& zone : std::filesystem::directory_iterator(thermalRoot, error)) {
            if (error) break;
            std::ifstream typeFile(zone.path() / "type");
            std::string type;
            if (!typeFile || !std::getline(typeFile, type)) continue;
            if (ambiguousTypes.find(type) != ambiguousTypes.end()) continue;
            if (zones.find(type) != zones.end()) {
                if (coverageIssue.empty()) {
                    coverageIssue = "duplicate thermal zone type: " + type;
                }
                zones.erase(type);
                ambiguousTypes.insert(type);
                continue;
            }
            zones[type] = zone.path();
        }
    }
    for (const auto& name : sensorNames) {
        std::string reading;
        const auto zone = zones.find(name);
        if (zone != zones.end()) {
            long long milliCelsius = 0;
            if (readIntegerFile(zone->second / "temp", milliCelsius)) {
                std::ostringstream formatted;
                formatted << std::fixed << std::setprecision(3)
                          << static_cast<double>(milliCelsius) / 1000.0;
                reading = formatted.str();
            }
        }
        sample.temperaturesC.emplace(name, reading.empty() ? "unavailable" : reading);
        if (reading.empty()) {
            if (std::find(requiredThermalSensorNames().begin(),
                          requiredThermalSensorNames().end(), name) !=
                    requiredThermalSensorNames().end() && coverageIssue.empty()) {
                coverageIssue = "thermal sensor unavailable: " + name;
            }
            continue;
        }
        const double celsius = std::stod(reading);
        const double limit = (name == "battery" || name == "qcom_qg")
            ? kCampaignBatteryLimitCelsius : kCampaignThermalLimitCelsius;
        if (celsius >= limit && !sample.thermalAbort) {
            sample.thermalAbort = true;
            sample.abortReason = name + " reached " + reading + " C (limit " +
                std::to_string(static_cast<int>(limit)) + " C)";
        }
    }
    // Fail closed: an unreadable, missing, or ambiguous sensor cannot silently
    // reduce thermal coverage.
    if (!coverageIssue.empty() && !sample.thermalAbort) {
        sample.thermalAbort = true;
        sample.abortReason = coverageIssue;
    }

    const auto devfreqRoot = sysfsRoot / "class/devfreq";
    error.clear();
    if (std::filesystem::exists(devfreqRoot, error) && !error) {
        for (const auto& device : std::filesystem::directory_iterator(devfreqRoot, error)) {
            if (error) break;
            const std::string name = device.path().filename().string();
            if (name.find("gpu") == std::string::npos) continue;
            long long frequency = 0;
            if (readIntegerFile(device.path() / "cur_freq", frequency)) {
                sample.gpuFrequencyHz = std::to_string(frequency);
                break;
            }
        }
    }
    return sample;
}

inline std::string temperatureDriftIssue(const TelemetrySample& previous,
                                         const TelemetrySample& current,
                                         double maximumDriftCelsius = 3.0) {
    for (const auto& sensor : requiredThermalSensorNames()) {
        const std::string& before = previous.temperaturesC.at(sensor);
        const std::string& now = current.temperaturesC.at(sensor);
        const bool beforeAvailable = before != "unavailable";
        const bool nowAvailable = now != "unavailable";
        if (beforeAvailable != nowAvailable) {
            return sensor + " availability changed between runs";
        }
        if (beforeAvailable &&
            std::abs(std::stod(now) - std::stod(before)) > maximumDriftCelsius) {
            return sensor + " changed by more than " +
                   std::to_string(maximumDriftCelsius) + " C between run starts";
        }
    }
    return {};
}

inline std::string telemetryCsvHeader() {
    std::string header = "timestamp,phase,execution_order,variant,shape,attempt";
    for (const auto& name : thermalSensorNames()) header += "," + name + "_C";
    return header + ",gpu_frequency_hz,thermal_abort,abort_reason\n";
}

inline std::string telemetryCsvRow(const TelemetrySample& sample) {
    std::ostringstream row;
    row << csvEscape(sample.timestamp) << ',' << csvEscape(sample.phase) << ','
        << sample.executionOrder << ',' << csvEscape(sample.variant) << ','
        << sample.shape << ',' << sample.attempt;
    for (const auto& name : thermalSensorNames()) {
        const auto found = sample.temperaturesC.find(name);
        row << ',' << (found == sample.temperaturesC.end() ? "" : found->second);
    }
    row << ',' << (sample.gpuFrequencyHz.empty() ? "unavailable" : sample.gpuFrequencyHz)
        << ',' << (sample.thermalAbort ? 1 : 0)
        << ',' << csvEscape(sample.abortReason) << '\n';
    return row.str();
}

struct ParsedBenchmark {
    bool valid = false;
    std::string error;
    double medianUs = 0.0;
    // Machine decisions use cvPercent, parsed from the full-precision cv_full
    // field. cvDisplayPercent is the human-readable two-decimal value.
    double cvPercent = 0.0;
    double cvDisplayPercent = 0.0;
    bool cvAvailable = false;
    bool noiseFlagHigh = false;
    double iqrUs = 0.0;
    bool iqrAvailable = false;
    std::string buildMode;
    std::string buildIdentitySha256;
    std::string buildType;
    std::string commit;
    std::string device;
    std::string vendorId;
    std::string deviceId;
    std::string deviceType;
    std::string sourceRevision;
    std::string sourceStateSha256;
    std::string manifestSha256;
    std::string kernelBenchExecutableSha256;
    std::string shaderSpirvSha256;
    std::uint32_t vendorIdValue = 0;
    std::uint32_t deviceIdValue = 0;
    bool vendorIdAvailable = false;
    bool deviceIdAvailable = false;
};

inline bool parseCampaignDouble(const std::string& text, double& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(value)) return false;
    out = value;
    return true;
}

// Authoritative target identity. Mesa Turnip reports the Joyeuse Adreno 618 as
// vendor 0x5143 (Qualcomm) with device id 0x06010800.
inline constexpr std::uint32_t kQualcommVendorId = 0x5143U;
inline constexpr std::uint32_t kAdreno618DeviceId = 0x06010800U;

inline std::string normalizedIdentifier(const std::string& value) {
    std::string normalized;
    normalized.reserve(value.size());
    for (const unsigned char character : value) {
        if (std::isalnum(character) != 0) {
            normalized += static_cast<char>(std::tolower(character));
        }
    }
    return normalized;
}

inline bool isAdreno618DeviceName(const std::string& name) {
    const std::string normalized = normalizedIdentifier(name);
    return normalized.find("adreno618") != std::string::npos ||
           normalized.find("adrenotm618") != std::string::npos;
}

inline bool isSoftwareDeviceName(const std::string& name) {
    const std::string normalized = normalizedIdentifier(name);
    return normalized.find("llvmpipe") != std::string::npos ||
           normalized.find("lavapipe") != std::string::npos ||
           normalized.find("swiftshader") != std::string::npos ||
           normalized.find("softwarerasterizer") != std::string::npos ||
           normalized.find("softpipe") != std::string::npos;
}

inline bool isHardwareGpuTypeName(const std::string& type) {
    return type == "Integrated GPU" || type == "Discrete GPU" ||
           type == "Virtual GPU";
}

inline bool isValidCommitString(const std::string& commit) {
    if (commit.empty() || normalizedIdentifier(commit) == "unknown") return false;
    if (commit.size() < 7U || commit.size() > 40U) return false;
    return std::all_of(commit.begin(), commit.end(), [](const unsigned char character) {
        return std::isxdigit(character) != 0;
    });
}

inline bool isSha256(const std::string& digest) {
    return digest.size() == 64U && std::all_of(
        digest.begin(), digest.end(), [](const unsigned char character) {
            return std::isxdigit(character) != 0;
        });
}

inline bool parseHexUint32(const std::string& text, std::uint32_t& out) {
    std::string value = text;
    if (value.rfind("0x", 0) == 0 || value.rfind("0X", 0) == 0) {
        value = value.substr(2);
    }
    if (value.empty() || value.size() > 8U) return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(value.c_str(), &end, 16);
    if (end == nullptr || *end != '\0' || errno == ERANGE) return false;
    out = static_cast<std::uint32_t>(parsed);
    return true;
}

inline bool parsePercentValue(std::string text, double& out) {
    if (!text.empty() && text.back() == '%') text.pop_back();
    return parseCampaignDouble(text, out) && out >= 0.0;
}

// Reads "key=value" out of a whitespace-separated stats line.
inline bool readCampaignField(const std::string& line, const std::string& key,
                              std::string& value) {
    const std::size_t at = line.find(key);
    if (at == std::string::npos) return false;
    const std::size_t begin = at + key.size();
    std::size_t end = begin;
    while (end < line.size() &&
           !std::isspace(static_cast<unsigned char>(line[end]))) {
        ++end;
    }
    value = line.substr(begin, end - begin);
    return !value.empty();
}

inline ParsedBenchmark parseBenchmarkOutput(const std::string& text,
                                            const std::string& expectedCommit,
                                            const std::string& expectedManifestSha256 = {}) {
    ParsedBenchmark result;
    std::string statsLine;

    std::size_t offset = 0;
    while (offset <= text.size()) {
        const std::size_t end = text.find('\n', offset);
        std::string line = text.substr(
            offset, end == std::string::npos ? std::string::npos : end - offset);
        if (!line.empty() && line.back() == '\r') line.pop_back();

        if (line.rfind("GPU command interval [us] ", 0) == 0) {
            statsLine = line;
        } else if (line.rfind("Build mode: ", 0) == 0) {
            result.buildMode = line.substr(std::string("Build mode: ").size());
        } else if (line.rfind("Build type: ", 0) == 0) {
            result.buildType = line.substr(std::string("Build type: ").size());
        } else if (line.rfind("Commit: ", 0) == 0) {
            result.commit = line.substr(std::string("Commit: ").size());
        } else if (line.rfind("Device: ", 0) == 0) {
            result.device = line.substr(std::string("Device: ").size());
        } else if (line.rfind("Vendor ID: ", 0) == 0) {
            result.vendorId = line.substr(std::string("Vendor ID: ").size());
        } else if (line.rfind("Device ID: ", 0) == 0) {
            result.deviceId = line.substr(std::string("Device ID: ").size());
        } else if (line.rfind("Device type: ", 0) == 0) {
            result.deviceType = line.substr(std::string("Device type: ").size());
        } else if (line.rfind("Source revision: ", 0) == 0) {
            result.sourceRevision = line.substr(std::string("Source revision: ").size());
        } else if (line.rfind("Source state SHA-256: ", 0) == 0) {
            result.sourceStateSha256 = line.substr(std::string("Source state SHA-256: ").size());
        } else if (line.rfind("Manifest SHA-256: ", 0) == 0) {
            result.manifestSha256 = line.substr(std::string("Manifest SHA-256: ").size());
        } else if (line.rfind("Kernel benchmark executable SHA-256: ", 0) == 0) {
            result.kernelBenchExecutableSha256 = line.substr(
                std::string("Kernel benchmark executable SHA-256: ").size());
        } else if (line.rfind("Shader SPIR-V SHA-256: ", 0) == 0) {
            result.shaderSpirvSha256 = line.substr(std::string("Shader SPIR-V SHA-256: ").size());
        }

        if (end == std::string::npos) break;
        offset = end + 1;
    }

    if (statsLine.empty()) {
        result.error = "missing 'GPU command interval' statistics line";
        return result;
    }
    if (result.buildMode.empty()) {
        result.error = "missing 'Build mode' line";
        return result;
    }
    if (result.buildType.empty()) {
        result.error = "missing 'Build type' line";
        return result;
    }
    if (result.commit.empty()) {
        result.error = "missing 'Commit' line";
        return result;
    }
    if (!isValidCommitString(result.commit)) {
        result.error = "invalid benchmark commit: " + result.commit;
        return result;
    }
    if (!expectedCommit.empty() &&
        normalizedIdentifier(result.commit) != normalizedIdentifier(expectedCommit)) {
        result.error = "benchmark commit " + result.commit +
                       " does not match campaign build commit " + expectedCommit;
        return result;
    }
    if (result.buildMode != "Production") {
        result.error = "benchmark build mode is not Production: " + result.buildMode;
        return result;
    }
    if (result.buildType != "Release") {
        result.error = "benchmark build type is not Release: " + result.buildType;
        return result;
    }
    if (result.device.empty()) {
        result.error = "missing 'Device' line";
        return result;
    }
    if (isSoftwareDeviceName(result.device)) {
        result.error = "benchmark device is a software rasterizer: " + result.device;
        return result;
    }
    if (!isAdreno618DeviceName(result.device)) {
        result.error = "benchmark device is not Adreno 618: " + result.device;
        return result;
    }
    if (result.vendorId.empty()) {
        result.error = "missing 'Vendor ID' line";
        return result;
    }
    if (!parseHexUint32(result.vendorId, result.vendorIdValue)) {
        result.error = "invalid vendor ID: " + result.vendorId;
        return result;
    }
    if (result.vendorIdValue != kQualcommVendorId) {
        result.error = "benchmark vendor ID is not Qualcomm: " + result.vendorId;
        return result;
    }
    result.vendorIdAvailable = true;
    if (result.deviceId.empty()) {
        result.error = "missing 'Device ID' line";
        return result;
    }
    if (!parseHexUint32(result.deviceId, result.deviceIdValue)) {
        result.error = "invalid device ID: " + result.deviceId;
        return result;
    }
    if (result.deviceIdValue != kAdreno618DeviceId) {
        result.error = "benchmark device ID is not Adreno 618: " + result.deviceId;
        return result;
    }
    result.deviceIdAvailable = true;
    if (result.deviceType.empty()) {
        result.error = "missing 'Device type' line";
        return result;
    }
    if (!isHardwareGpuTypeName(result.deviceType)) {
        result.error = "benchmark device type is not a hardware GPU: " +
                       result.deviceType;
        return result;
    }
    if (!expectedManifestSha256.empty()) {
        if (!isValidCommitString(result.sourceRevision) ||
            result.sourceRevision.size() != 40U) {
            result.error = "missing or invalid full source revision";
            return result;
        }
        if (!isSha256(result.sourceStateSha256) ||
            !isSha256(result.manifestSha256) ||
            !isSha256(result.kernelBenchExecutableSha256)) {
            result.error = "missing or invalid benchmark build identity hashes";
            return result;
        }
        if (result.manifestSha256 != expectedManifestSha256) {
            result.error = "benchmark manifest SHA-256 does not match campaign identity";
            return result;
        }
        if (!result.shaderSpirvSha256.empty() &&
            !isSha256(result.shaderSpirvSha256)) {
            result.error = "invalid selected shader SPIR-V SHA-256";
            return result;
        }
    }

    std::string field;
    if (!readCampaignField(statsLine, "median=", field)) {
        result.error = "missing 'median=' field in the GPU command interval line";
        return result;
    }
    if (!parseCampaignDouble(field, result.medianUs) || !(result.medianUs > 0.0)) {
        result.error = "invalid median GPU command interval: " + field;
        return result;
    }

    if (!readCampaignField(statsLine, "cv=", field)) {
        result.error = "missing 'cv=' field in the GPU command interval line";
        return result;
    }
    if (field == "N/A") {
        if (statsLine.find("NOISE=HIGH") != std::string::npos) {
            result.error = "NOISE=HIGH is contradictory when cv is N/A";
            return result;
        }
        result.cvAvailable = false;
    } else {
        if (!parsePercentValue(field, result.cvDisplayPercent)) {
            result.error = "invalid cv field: " + field;
            return result;
        }
        std::string fullField;
        if (!readCampaignField(statsLine, "cv_full=", fullField)) {
            result.error = "missing 'cv_full=' machine-readable field";
            return result;
        }
        if (!parsePercentValue(fullField, result.cvPercent)) {
            result.error = "invalid cv_full field: " + fullField;
            return result;
        }
        result.cvAvailable = true;
        result.noiseFlagHigh = statsLine.find("NOISE=HIGH") != std::string::npos;
        // The visible flag and the full-precision value must agree exactly, so
        // a truncated cv=5.00% can never hide a NOISE=HIGH verdict or invent one.
        const bool fullValueHigh = ace::internal::noiseHigh(result.cvPercent, 2U);
        if (result.noiseFlagHigh != fullValueHigh) {
            result.error = std::string("NOISE flag contradicts cv_full=") +
                           fullField;
            return result;
        }
    }

    if (!readCampaignField(statsLine, "iqr=", field)) {
        result.error = "missing 'iqr=' field in the GPU command interval line";
        return result;
    }
    if (field == "N/A") {
        result.iqrAvailable = false;
    } else if (!parseCampaignDouble(field, result.iqrUs) || result.iqrUs < 0.0) {
        result.error = "invalid iqr field: " + field;
        return result;
    } else {
        result.iqrAvailable = true;
    }

    result.valid = true;
    return result;
}

struct CampaignRun {
    std::string variant;
    int shape = 0;
    int runIndex = 0; // 0-based index within this variant and shape.
    int order = 0;    // 1-based position in the serial execution sequence.
};

// Alternates A-B, B-A, A-B, ... and repeats each configuration per shape.
inline std::vector<CampaignRun> planCampaign(const std::string& variantA,
                                             const std::string& variantB,
                                             const std::vector<int>& shapes,
                                             int runsPerVariant) {
    std::vector<CampaignRun> plan;
    if (runsPerVariant <= 0) return plan;
    int order = 1;
    for (const int shape : shapes) {
        for (int run = 0; run < runsPerVariant; ++run) {
            const bool aFirst = run % 2 == 0;
            plan.push_back({aFirst ? variantA : variantB, shape, run, order++});
            plan.push_back({aFirst ? variantB : variantA, shape, run, order++});
        }
    }
    return plan;
}

inline std::string shellQuote(const std::string& value) {
    std::string quoted = "'";
    for (const char character : value) {
        if (character == '\'') {
            quoted += "'\\''";
        } else {
            quoted += character;
        }
    }
    quoted += "'";
    return quoted;
}

// One independent benchmark process per run; stdout and stderr are merged so
// the raw log keeps everything the process reported.
inline std::string buildBenchmarkCommand(const std::string& benchPath,
                                         const CampaignRun& run, int warmup,
                                         int iterations) {
    return shellQuote(benchPath) + ' ' + shellQuote(run.variant) +
           " --rows " + std::to_string(run.shape) + " --inner " +
           std::to_string(run.shape) + " --columns " +
           std::to_string(run.shape) + " --warmup " + std::to_string(warmup) +
           " --iterations " + std::to_string(iterations) + " 2>&1";
}

struct CommandResult {
    int exitStatus = -1;
    std::string output;
};

inline CommandResult runCampaignCommand(const std::string& command) {
    CommandResult result;
    std::FILE* pipe = ::popen(command.c_str(), "r");
    if (pipe == nullptr) return result;

    char buffer[4096];
    std::size_t read = 0;
    while ((read = std::fread(buffer, 1, sizeof(buffer), pipe)) > 0) {
        result.output.append(buffer, read);
    }
    const int status = ::pclose(pipe);
    result.exitStatus =
        (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
    return result;
}

struct MonitoredCommandResult : CommandResult {
    bool thermalAbort = false;
    bool interrupted = false;
    bool timedOut = false;
    std::string abortReason;
    std::string cleanupError;
    bool childRunning = false;
    bool childReaped = false;
};

class MonitoredCommandException : public std::exception {
public:
    MonitoredCommandException(MonitoredCommandResult partial,
                              std::exception_ptr original,
                              std::string cleanupError)
        : partial_(std::move(partial)), original_(std::move(original)),
          cleanupError_(std::move(cleanupError)) {}

    const char* what() const noexcept override {
        return "monitored command failed; original exception is available";
    }
    const MonitoredCommandResult& partial() const noexcept { return partial_; }
    const std::string& cleanupError() const noexcept { return cleanupError_; }
    [[noreturn]] void rethrowOriginal() const { std::rethrow_exception(original_); }

private:
    MonitoredCommandResult partial_;
    std::exception_ptr original_;
    std::string cleanupError_;
};

// Poll child output and thermal state while the benchmark is running. A
// threshold crossing, a wall-clock timeout, or a parent signal terminates the
// shell and its benchmark process group. The child is always reaped before the
// function returns or propagates an exception.
template <typename SampleCallback>
inline MonitoredCommandResult runMonitoredCampaignCommand(
    const std::string& command, SampleCallback&& sampleCallback,
    int sampleIntervalMilliseconds = 250,
    int timeoutSeconds = kCampaignDefaultTimeoutSeconds) {
    if (timeoutSeconds <= 0)
        throw std::invalid_argument("timeoutSeconds must be positive");
    if (sampleIntervalMilliseconds <= 0)
        throw std::invalid_argument("sampleIntervalMilliseconds must be positive");

    MonitoredCommandResult result;
    int outputPipe[2];
    if (campaignSyscallHooks().pipe(outputPipe) != 0) return result;
    const pid_t child = ::fork();
    if (child == -1) {
        ::close(outputPipe[0]);
        ::close(outputPipe[1]);
        return result;
    }
    if (child == 0) {
        ::setpgid(0, 0);
        ::close(outputPipe[0]);
        ::dup2(outputPipe[1], STDOUT_FILENO);
        ::dup2(outputPipe[1], STDERR_FILENO);
        ::close(outputPipe[1]);
        ::execl("/bin/sh", "sh", "-c", command.c_str(),
                static_cast<char*>(nullptr));
        _exit(127);
    }
    bool processGroupEstablished = (campaignSyscallHooks().setpgid(child, child) == 0);
    if (!processGroupEstablished) {
        const pid_t group = campaignSyscallHooks().getpgid(child);
        processGroupEstablished = group == child;
    }

    bool childDone = false;
    bool pipeDone = false;
    bool statusCollected = false;
    bool childDoneAtSet = false;
    bool terminationAttempted = false;
    bool outputTruncated = false;
    int childStatus = 0;
    std::size_t storedOutputBytes = 0;
    std::chrono::steady_clock::time_point childDoneAt;
    const auto started = std::chrono::steady_clock::now();

    auto appendCleanup = [&](const std::string& text) noexcept {
        try {
            if (text.empty()) return;
            if (!result.cleanupError.empty()) result.cleanupError += "; ";
            result.cleanupError += text;
        } catch (...) {
        }
    };
    auto appendOutput = [&](const char* data, const std::size_t count) noexcept {
        try {
            if (outputTruncated) return;
            const std::size_t remaining = storedOutputBytes < kCampaignMaxOutputBytes
                ? kCampaignMaxOutputBytes - storedOutputBytes : 0U;
            const std::size_t keep = std::min(count, remaining);
            if (keep > 0) result.output.append(data, keep);
            storedOutputBytes += keep;
            if (keep < count) {
                outputTruncated = true;
                result.output.append(kCampaignOutputTruncatedMarker);
            }
        } catch (...) {
            outputTruncated = true;
        }
    };
    auto signalChild = [&](const int signal) noexcept {
        bool sent = false;
        if (processGroupEstablished) {
            if (campaignSyscallHooks().kill(-child, signal) == 0) sent = true;
            else if (errno != ESRCH && campaignSyscallHooks().kill(child, signal) != 0 && errno != ESRCH)
                return false;
        }
        if (!sent && campaignSyscallHooks().kill(child, signal) != 0 && errno != ESRCH) return false;
        return true;
    };
    auto noteChildDone = [&]() {
        childDone = true;
        if (!childDoneAtSet) {
            childDoneAt = std::chrono::steady_clock::now();
            childDoneAtSet = true;
        }
    };
    auto reapChildBounded = [&]() noexcept {
        if (result.childReaped) return true;
        const auto reapDeadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(kCampaignReapTimeoutMs);
        for (;;) {
            const pid_t waited =
                campaignSyscallHooks().waitpid(child, &childStatus, WNOHANG);
            if (waited == child) {
                noteChildDone();
                statusCollected = true;
                result.childRunning = false;
                result.childReaped = true;
                return true;
            }
            if (waited == -1 && errno == ECHILD) {
                noteChildDone();
                result.childRunning = false;
                result.childReaped = false;
                appendCleanup("waitpid returned ECHILD before child status was collected");
                return false;
            }
            if (waited == -1 && errno != EINTR) {
                appendCleanup("waitpid failed: " + std::string(std::strerror(errno)));
                return false;
            }
            if (std::chrono::steady_clock::now() >= reapDeadline) {
                appendCleanup("child not reaped within 5000 ms after SIGKILL");
                return false;
            }
            ::usleep(50000);
        }
    };
    auto drainOutput = [&]() {
        std::size_t drained = 0;
        const auto drainStart = std::chrono::steady_clock::now();
        for (;;) {
            if (drained >= kCampaignDrainMaxBytesPerIteration) break;
            if (std::chrono::steady_clock::now() - drainStart >=
                std::chrono::milliseconds(kCampaignDrainMaxTimePerIterationMs)) break;
            char buffer[4096];
            const ssize_t count = campaignSyscallHooks().read(
                outputPipe[0], buffer, sizeof(buffer));
            if (count > 0) {
                appendOutput(buffer, static_cast<std::size_t>(count));
                drained += static_cast<std::size_t>(count);
                continue;
            }
            if (count == 0) {
                pipeDone = true;
                break;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            appendCleanup("read failed: " + std::string(std::strerror(errno)));
            pipeDone = true;
            break;
        }
    };
    auto pollChild = [&]() {
        if (childDone) return;
        const pid_t waited =
            campaignSyscallHooks().waitpid(child, &childStatus, WNOHANG);
        if (waited == child) {
            noteChildDone();
            statusCollected = true;
            result.childRunning = false;
            result.childReaped = true;
        } else if (waited == 0) {
            return;
        } else if (waited == -1 && errno == ECHILD) {
            noteChildDone();
            result.childRunning = false;
            result.childReaped = false;
            appendCleanup("waitpid returned ECHILD before child status was collected");
        } else if (waited == -1 && errno != EINTR) {
            appendCleanup("waitpid failed: " +
                          std::string(std::strerror(errno)));
            throw std::runtime_error("waitpid failed: " +
                                     std::string(std::strerror(errno)));
        }
    };
    result.childRunning = true;
    auto terminateChild = [&]() noexcept -> std::string {
        if (result.childReaped) return std::string{};
        const bool termFailed = !signalChild(SIGTERM);
        ::usleep(100000);
        // A descendant or a TERM-ignoring child may survive SIGTERM.
        const bool killFailed = !signalChild(SIGKILL);
        const bool reaped = reapChildBounded();
        std::string errors;
        try {
            if (termFailed) errors = "SIGTERM failed";
            if (killFailed) errors += (errors.empty() ? "" : "; ") + std::string("SIGKILL failed");
            if (!reaped) errors += (errors.empty() ? "" : "; ") + std::string("waitpid failed after SIGKILL");
            if (!processGroupEstablished) errors += (errors.empty() ? "" : "; ") + std::string("process-group unavailable, only direct child targeted");
        } catch (...) {
            return std::string("cleanup diagnostics allocation failed");
        }
        return errors;
    };

    if (!processGroupEstablished) {
        std::string cleanup;
        if (campaignSyscallHooks().kill(child, SIGKILL) != 0 && errno != ESRCH)
            cleanup = "SIGKILL failed: " + std::string(std::strerror(errno));
        reapChildBounded();
        appendCleanup(cleanup);
        ::close(outputPipe[0]);
        ::close(outputPipe[1]);
        const std::string cleanupError = result.cleanupError;
        throw MonitoredCommandException(
            std::move(result),
            std::make_exception_ptr(std::runtime_error(
                "could not establish benchmark process group")),
            cleanupError);
    }
    ::close(outputPipe[1]);
    const int flags =
        campaignSyscallHooks().fcntl(outputPipe[0], F_GETFL, 0);
    const bool nonBlocking = flags >= 0 &&
        campaignSyscallHooks().fcntl(
            outputPipe[0], F_SETFL, flags | O_NONBLOCK) == 0;
    if (!nonBlocking) {
        const int nonBlockingError = errno;
        const std::string cleanup = terminateChild();
        appendCleanup(cleanup);
        ::close(outputPipe[0]);
        const std::string reason =
            "could not set the child output pipe non-blocking: " +
            std::string(std::strerror(nonBlockingError));
        appendCleanup(reason);
        const std::string cleanupError = result.cleanupError;
        throw MonitoredCommandException(
            std::move(result),
            std::make_exception_ptr(std::runtime_error(reason)),
            cleanupError);
    }
    auto boundedSleep = [&]() noexcept {
        long long sleepMilliseconds =
            std::min<long long>(sampleIntervalMilliseconds, kCampaignPollCapMs);
        if (!childDone) {
            const auto deadline = started + std::chrono::seconds(timeoutSeconds);
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            if (remaining < sleepMilliseconds) sleepMilliseconds = remaining;
        } else if (childDoneAtSet) {
            const auto drainEnd =
                childDoneAt + std::chrono::milliseconds(kCampaignDrainTimeoutMs);
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                drainEnd - std::chrono::steady_clock::now()).count();
            if (remaining < sleepMilliseconds) sleepMilliseconds = remaining;
        }
        if (sleepMilliseconds < 1) sleepMilliseconds = 1;
        ::usleep(static_cast<useconds_t>(sleepMilliseconds) * 1000U);
    };

    try {
        while (!childDone || !pipeDone) {
            // Drain first, but only a bounded slice, so a flooding child cannot
            // starve the waitpid/deadline/interrupt checks below.
            drainOutput();
            pollChild();
            if (childDone && !childDoneAtSet) {
                childDoneAt = std::chrono::steady_clock::now();
                childDoneAtSet = true;
            }
            if (!childDone && !terminationAttempted) {
                bool abort = false;
                if (campaignInterrupted()) {
                    result.interrupted = true;
                    result.abortReason = "interrupted by signal";
                    abort = true;
                } else if (std::chrono::steady_clock::now() - started >=
                           std::chrono::seconds(timeoutSeconds)) {
                    result.timedOut = true;
                    result.abortReason = "wall-clock timeout after " +
                        std::to_string(timeoutSeconds) + " s";
                    try {
                        result.output.append("\nWALL-CLOCK TIMEOUT after " +
                                             std::to_string(timeoutSeconds) + " s\n");
                    } catch (...) {
                    }
                    abort = true;
                } else {
                    TelemetrySample sample = sampleCallback("during");
                    if (sample.thermalAbort) {
                        result.thermalAbort = true;
                        result.abortReason = sample.abortReason;
                        abort = true;
                    }
                }
                if (abort) {
                    terminationAttempted = true;
                    const std::string cleanup = terminateChild();
                    appendCleanup(cleanup);
                    if (!result.childReaped) {
                        // Unkillable child: stop monitoring and report it
                        // instead of polling forever.
                        childDone = true;
                        break;
                    }
                    if (!childDoneAtSet) {
                        childDoneAt = std::chrono::steady_clock::now();
                        childDoneAtSet = true;
                    }
                    continue;
                }
            }
            if (childDone && !pipeDone && childDoneAtSet &&
                std::chrono::steady_clock::now() >=
                    childDoneAt + std::chrono::milliseconds(kCampaignDrainTimeoutMs)) {
                appendCleanup(
                    "output pipe still open after child exit (descendant holds stdout)");
                break;
            }
            if (childDone && pipeDone) break;
            boundedSleep();
        }
    } catch (...) {
        const std::exception_ptr original = std::current_exception();
        const std::string cleanup = terminateChild();
        appendCleanup(cleanup);
        childDone = true;
        const auto drainDeadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(kCampaignDrainTimeoutMs);
        while (!pipeDone && std::chrono::steady_clock::now() < drainDeadline) {
            drainOutput();
            if (!pipeDone) ::usleep(1000);
        }
        ::close(outputPipe[0]);
        const std::string cleanupError = result.cleanupError;
        throw MonitoredCommandException(std::move(result), original, cleanupError);
    }
    if (::close(outputPipe[0]) != 0)
        appendCleanup("closing child output pipe failed");
    // The loop only exits after the child reached a terminal wait state, so no
    // post-loop reap (which could block) is needed.
    result.exitStatus =
        statusCollected && WIFEXITED(childStatus) ? WEXITSTATUS(childStatus) : -1;
    if (result.thermalAbort || result.interrupted || result.timedOut) {
        result.exitStatus = 128 + SIGTERM;
    }
    return result;
}

struct CampaignRunRecord {
    CampaignRun run;
    int attempt = 1;
    bool finalAttempt = true;
    int exitStatus = -1;
    bool parsed = false;
    ParsedBenchmark parse;
    std::string retryReason;

    bool noisy() const {
        return parsed && parse.cvAvailable &&
               ace::internal::noiseHigh(parse.cvPercent, 2U);
    }

    bool valid() const {
        return exitStatus == 0 && parsed && parse.cvAvailable && !noisy();
    }
};

struct CampaignSummary {
    int runsTotal = 0;
    int runsValid = 0;
    double medianUs = 0.0;
    double iqrUs = 0.0;
    double cvPercent = 0.0;
    bool cvAvailable = false;
    // Promotion validity: complete data, defined CV, and no high-noise flag.
    bool valid = false;
};

// Cross-run statistics are computed from the per-process medians only.
// expectedRuns is the number of processes planned for this variant and shape;
// a missing process invalidates the summary even if the completed ones parsed.
inline CampaignSummary summarizeVariantShape(
    const std::vector<CampaignRunRecord>& records, const std::string& variant,
    const int shape, const int expectedRuns) {
    CampaignSummary summary;
    std::vector<double> medians;
    for (const auto& record : records) {
        if (record.run.variant != variant || record.run.shape != shape) continue;
        if (!record.finalAttempt) continue;
        ++summary.runsTotal;
        if (!record.valid()) continue;
        medians.push_back(record.parse.medianUs);
    }
    summary.runsValid = static_cast<int>(medians.size());
    if (!medians.empty()) {
        summary.medianUs = median(medians);
        summary.iqrUs = interquartileRange(medians);
    }
    summary.cvAvailable = cvDefined(medians);
    summary.cvPercent = summary.cvAvailable ? cvPercent(medians) : 0.0;
    const bool complete = expectedRuns > 0 &&
                          summary.runsTotal == expectedRuns &&
                          summary.runsValid == expectedRuns;
    summary.valid = complete && summary.cvAvailable &&
                    !noiseHigh(summary.cvPercent,
                               static_cast<std::size_t>(summary.runsValid));
    return summary;
}

inline std::string campaignCsvHeader() {
    return "variant,shape,run_index,execution_order,attempt,exit_status,valid,noise,"
           "median_gpu_us,cv_percent,iqr_us,build_commit,build_mode,build_identity_sha256,retry_reason\n";
}

inline std::string campaignCsvRow(const CampaignRunRecord& record) {
    std::ostringstream row;
    row << std::fixed << std::setprecision(2);
    row << record.run.variant << ',' << record.run.shape << ','
        << record.run.runIndex << ',' << record.run.order << ','
        << record.attempt << ',' << record.exitStatus << ','
        << (record.valid() ? 1 : 0) << ','
        << (record.noisy() ? "HIGH" : "OK") << ',';
    if (record.parsed) row << record.parse.medianUs;
    row << ',';
    if (record.parsed && record.parse.cvAvailable) {
        row << std::setprecision(std::numeric_limits<double>::max_digits10)
            << record.parse.cvPercent;
    }
    row << ',' << std::setprecision(2);
    if (record.parsed && record.parse.iqrAvailable) row << record.parse.iqrUs;
    row << ',' << record.parse.commit << ',' << record.parse.buildMode << ','
        << record.parse.manifestSha256 << ',' << csvEscape(record.retryReason) << '\n';
    return row.str();
}

inline std::string campaignStatsCsvHeader() {
    return "variant,shape,runs_total,runs_valid,median_gpu_us,iqr_us,cv_percent,"
           "noise,valid\n";
}

inline std::string campaignStatsCsvRow(const CampaignSummary& summary,
                                       const std::string& variant,
                                       const int shape) {
    std::ostringstream row;
    row << std::fixed << std::setprecision(2);
    row << variant << ',' << shape << ',' << summary.runsTotal << ','
        << summary.runsValid << ',';
    if (summary.runsValid > 0) row << summary.medianUs;
    row << ',';
    if (summary.runsValid > 0) row << summary.iqrUs;
    row << ',';
    if (summary.cvAvailable) {
        row << std::setprecision(std::numeric_limits<double>::max_digits10)
            << summary.cvPercent;
    }
    row << ',';
    if (!summary.cvAvailable) {
        row << "N/A";
    } else if (noiseHigh(summary.cvPercent,
                         static_cast<std::size_t>(summary.runsValid))) {
        row << "HIGH";
    } else {
        row << "OK";
    }
    row << ',' << (summary.valid ? 1 : 0) << '\n';
    return row.str();
}

} // namespace ace::internal
