#include "ace/benchmark_campaign.hpp"
#include "ace/version.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <cerrno>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <poll.h>

namespace {

namespace fs = std::filesystem;

using ace::internal::CampaignRun;
using ace::internal::CampaignRunRecord;
using ace::internal::CampaignSummary;
using ace::internal::ParsedBenchmark;

#ifndef ACE_BUILD_COMMIT
#define ACE_BUILD_COMMIT "unknown"
#endif

const std::string kBuildCommit = ACE_BUILD_COMMIT;
const std::string kTestCommit =
    "abca082c9f492c5d6d2b26176ca982206f0a1834";

std::string provenanceHeader(
    const std::string& commit = kBuildCommit,
    const std::string& buildMode = "Production",
    const std::string& buildType = "Release",
    const std::string& device = "Turnip Adreno (TM) 618",
    const std::string& vendorId = "0x5143",
    const std::string& deviceId = "0x06010800",
    const std::string& deviceType = "Integrated GPU") {
    return "Build mode: " + buildMode + "\n" +
           "Build type: " + buildType + "\n" +
           "Commit: " + commit + "\n" +
           "Device: " + device + "\n" +
           "Vendor ID: " + vendorId + "\n" +
           "Device ID: " + deviceId + "\n" +
           "Device type: " + deviceType + "\n";
}

std::string validBenchmarkText(
    const std::string& commit = kTestCommit,
    const std::string& buildMode = "Production",
    const std::string& buildType = "Release",
    const std::string& device = "Turnip Adreno (TM) 618",
    const std::string& vendorId = "0x5143",
    const std::string& deviceId = "0x06010800",
    const std::string& deviceType = "Integrated GPU",
    const std::string& cvDisplay = "3.21",
    const std::string& cvFull = "3.2142857142857144",
    const bool noise = false,
    const bool includeCvFull = true) {
    std::string text =
        "ACE P8 kernel benchmark: matmul-register2x16\n" +
        provenanceHeader(commit, buildMode, buildType, device, vendorId,
                         deviceId, deviceType) +
        "Warm-up iterations: 3\n"
        "GPU command interval [us] avg=10.00 median=9.50 min=9.00 max=11.00 "
        "sd=0.71 cv=" + cvDisplay + "%";
    if (includeCvFull) text += " cv_full=" + cvFull + "%";
    text += " p95=11.00 iqr=1.00";
    if (noise) text += " NOISE=HIGH";
    text += "\n";
    return text;
}

double csvDouble(const std::string& text) {
    double value = 0.0;
    if (!ace::internal::parseCampaignDouble(text, value)) {
        throw std::runtime_error("CSV field is not a finite number: " + text);
    }
    return value;
}

void require(const bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void requireClose(const double actual, const double expected,
                  const double tolerance, const char* message) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(message);
    }
}

std::string readFile(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::size_t end = text.find('\n', offset);
        lines.push_back(text.substr(
            offset, end == std::string::npos ? std::string::npos : end - offset));
        if (end == std::string::npos) break;
        offset = end + 1;
    }
    return lines;
}

std::string firstLine(const std::string& text) {
    const std::size_t end = text.find('\n');
    std::string line = text.substr(0, end);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

std::string headerLine(const std::string& header) {
    return firstLine(header);
}

std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t offset = 0;
    while (offset <= line.size()) {
        const std::size_t comma = line.find(',', offset);
        fields.push_back(line.substr(
            offset,
            comma == std::string::npos ? std::string::npos : comma - offset));
        if (comma == std::string::npos) break;
        offset = comma + 1;
    }
    return fields;
}

fs::path makeTempDir(const std::string& name) {
    const fs::path directory = fs::temp_directory_path() /
        (name + "-" + std::to_string(static_cast<long long>(::getpid())));
    fs::remove_all(directory);
    fs::create_directories(directory);
    return directory;
}

void testIntegerFileParser() {
    const fs::path base = makeTempDir("ace-integer-parser");
    const auto check = [&](const std::string& name, const std::string& contents,
                           const bool expectedValid, const long long expectedValue = 0) {
        const fs::path path = base / name;
        std::ofstream output(path, std::ios::binary);
        require(static_cast<bool>(output), "cannot create integer parser fixture " + name);
        output << contents;
        require(static_cast<bool>(output), "cannot write integer parser fixture " + name);
        output.close();
        require(!output.fail(), "cannot close integer parser fixture " + name);
        long long value = 0;
        const bool valid = ace::internal::readIntegerFile(path, value);
        require(valid == expectedValid,
                "readIntegerFile validity mismatch for " + name);
        if (expectedValid) {
            require(value == expectedValue,
                    "readIntegerFile value mismatch for " + name);
        }
    };

    check("plain", "37000\n", true, 37000);
    check("trailing-junk", "37000abc\n", false);
    check("empty", "", false);
    check("whitespace-only", " \t\r\n", false);
    check("malformed-decimal", "37.5\n", false);
    check("malformed-hex", "0x10\n", false);
    check("overflow", "9223372036854775808\n", false);
    check("underflow", "-9223372036854775809\n", false);
    check("llong-max", "9223372036854775807\n", true,
          std::numeric_limits<long long>::max());
    check("llong-min", "-9223372036854775808\n", true,
          std::numeric_limits<long long>::min());
    check("leading-trailing-whitespace", " \t37000 \r\n", true, 37000);
}

void createRequiredSensors(const fs::path& sysfs,
                           const std::string& temperature = "40000\n");

void testThermalMappingRegressions() {
    const fs::path base = makeTempDir("ace-thermal-mapping");
    const fs::path singleSysfs = base / "single";
    createRequiredSensors(singleSysfs);
    const fs::path optionalZone = singleSysfs / "class/thermal/thermal_zone-optional";
    fs::create_directories(optionalZone);
    std::ofstream(optionalZone / "type") << "aoss0-thermal\n";
    std::ofstream(optionalZone / "temp") << "41000\n";
    const auto single = ace::internal::readTelemetry(singleSysfs, "test");
    require(!single.thermalAbort &&
                single.temperaturesC.at("aoss0-thermal") == "41.000",
            "a single non-required telemetry sensor must remain readable");

    const auto makeDuplicateFixture = [&](const std::string& directory,
                                          const std::string& type,
                                          const bool duplicate) {
        const fs::path sysfs = base / directory;
        createRequiredSensors(sysfs);
        if (duplicate) {
            for (const char* zoneName : {"thermal_zone-extra", "thermal_zone-extra2"}) {
                const fs::path zone = sysfs / "class/thermal" / zoneName;
                fs::create_directories(zone);
                std::ofstream(zone / "type") << type << '\n';
                std::ofstream(zone / "temp") << "41000\n";
            }
        }
        return ace::internal::readTelemetry(sysfs, "test");
    };

    const auto duplicateRequired =
        makeDuplicateFixture("required", "gpuss0-thermal", true);
    require(duplicateRequired.thermalAbort &&
                duplicateRequired.abortReason.find(
                    "duplicate thermal zone type: gpuss0-thermal") != std::string::npos,
            "duplicate required sensor types must abort");
    const auto duplicateTelemetry =
        makeDuplicateFixture("telemetry", "aoss0-thermal", true);
    require(duplicateTelemetry.thermalAbort &&
                duplicateTelemetry.abortReason.find(
                    "duplicate thermal zone type: aoss0-thermal") != std::string::npos,
            "duplicate non-required telemetry sensor types must abort");
    const auto duplicateUnlisted =
        makeDuplicateFixture("unlisted", "unlisted-zone", true);
    require(duplicateUnlisted.thermalAbort &&
                duplicateUnlisted.abortReason.find(
                    "duplicate thermal zone type: unlisted-zone") != std::string::npos,
            "duplicate unlisted sensor types must be rejected as ambiguous");
    const auto unlistedSingle =
        makeDuplicateFixture("unlisted-single", "unlisted-zone", false);
    require(!unlistedSingle.thermalAbort,
            "a single unlisted zone must not fail required sensor coverage");
}

void createRequiredSensors(const fs::path& sysfs,
                           const std::string& temperature) {
    const auto thermal = sysfs / "class/thermal";
    const auto& sensors = ace::internal::requiredThermalSensorNames();
    for (std::size_t i = 0; i < sensors.size(); ++i) {
        const fs::path zone = thermal / ("thermal_zone" + std::to_string(i));
        fs::create_directories(zone);
        std::ofstream(zone / "type") << sensors[i] << '\n';
        std::ofstream(zone / "temp") << temperature;
    }
}

fs::path writeFakeBench(const fs::path& directory, const std::string& name,
                        const std::string& body) {
    const fs::path path = directory / name;
    {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("cannot write " + path.string());
        out << "#!/bin/sh\nset -eu\n" << body;
    }
    fs::permissions(path,
                    fs::perms::owner_exec | fs::perms::group_exec |
                        fs::perms::others_exec,
                    fs::perm_options::add);
    return path;
}

void testParser() {
    const std::string valid = validBenchmarkText();
    const ParsedBenchmark parsed =
        ace::internal::parseBenchmarkOutput(valid, kTestCommit);
    require(parsed.valid, "valid benchmark output must parse");
    requireClose(parsed.medianUs, 9.5, 0.0, "median must parse exactly");
    require(parsed.cvAvailable, "cv must be available when printed as a percent");
    requireClose(parsed.cvPercent, 3.2142857142857144, 1.0e-15,
                 "cv must parse from cv_full, not the two-decimal display");
    requireClose(parsed.cvDisplayPercent, 3.21, 1.0e-12,
                 "display cv must be captured separately");
    require(!parsed.noiseFlagHigh, "below-threshold cv must not claim NOISE=HIGH");
    require(parsed.iqrAvailable, "iqr must be available");
    requireClose(parsed.iqrUs, 1.0, 0.0, "iqr must parse exactly");
    require(parsed.buildMode == "Production", "build mode must be captured");
    require(parsed.buildType == "Release", "build type must be captured");
    require(parsed.commit == kTestCommit, "commit must be captured");
    require(parsed.device == "Turnip Adreno (TM) 618", "device must be captured");
    require(parsed.vendorIdAvailable && parsed.vendorIdValue == 0x5143U,
            "Qualcomm vendor ID must be captured");
    require(parsed.deviceIdAvailable && parsed.deviceIdValue == 0x06010800U,
            "Adreno 618 device ID must be captured");
    require(parsed.deviceType == "Integrated GPU", "device type must be captured");

    require(!ace::internal::parseBenchmarkOutput("", kTestCommit).valid,
            "empty output must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 "Build mode: Production\nBuild type: Release\n"
                 "Device: Turnip Adreno 618\nCommit: abc\n", kTestCommit).valid,
            "output without the GPU command interval line must be rejected");

    // Build provenance.
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Development"), kTestCommit).valid,
            "Development build mode must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Debug", "Debug"), kTestCommit).valid,
            "Debug+OFF build mode must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Debug"), kTestCommit).valid,
            "Debug build type must be rejected");
    std::string missingBuildType = valid;
    missingBuildType.erase(missingBuildType.find("Build type: Release\n"),
                           std::string("Build type: Release\n").size());
    require(!ace::internal::parseBenchmarkOutput(missingBuildType, kTestCommit).valid,
            "missing build type must be rejected");

    // Commit identity.
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText("unknown"), kTestCommit).valid,
            "unknown commit must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText("abc"), kTestCommit).valid,
            "malformed commit must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText("zzzzzzz"), kTestCommit).valid,
            "non-hex commit must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText("0000000000000000000000000000000000000000"),
                 kTestCommit).valid,
            "mismatched commit must be rejected");
    std::string missingCommit = valid;
    missingCommit.erase(missingCommit.find("Commit: " + kTestCommit + "\n"),
                        ("Commit: " + kTestCommit + "\n").size());
    require(!ace::internal::parseBenchmarkOutput(missingCommit, kTestCommit).valid,
            "missing commit must be rejected");

    // Device identity.
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "llvmpipe (LLVM 15.0.7, 256 bits)"),
                 kTestCommit).valid,
            "software device must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "Turnip Adreno (TM) 640"),
                 kTestCommit).valid,
            "Adreno other than 618 must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "Turnip Adreno (TM) 618 software rasterizer"),
                 kTestCommit).valid,
            "software rasterizer with an Adreno 618 name must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "Turnip Adreno (TM) 618", "0x10005"),
                 kTestCommit).valid,
            "non-Qualcomm vendor must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "Turnip Adreno (TM) 618", "0x5143",
                                    "0x06010900"),
                 kTestCommit).valid,
            "non-Adreno-618 device ID must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 validBenchmarkText(kTestCommit, "Production", "Release",
                                    "Turnip Adreno (TM) 618", "0x5143",
                                    "0x06010800", "CPU"),
                 kTestCommit).valid,
            "CPU device type must be rejected");
    std::string missingVendor = valid;
    missingVendor.erase(missingVendor.find("Vendor ID: 0x5143\n"),
                        std::string("Vendor ID: 0x5143\n").size());
    require(!ace::internal::parseBenchmarkOutput(missingVendor, kTestCommit).valid,
            "missing vendor ID must be rejected");
    std::string missingDeviceId = valid;
    missingDeviceId.erase(missingDeviceId.find("Device ID: 0x06010800\n"),
                          std::string("Device ID: 0x06010800\n").size());
    require(!ace::internal::parseBenchmarkOutput(missingDeviceId, kTestCommit).valid,
            "missing device ID must be rejected");
    std::string missingDeviceType = valid;
    missingDeviceType.erase(missingDeviceType.find("Device type: Integrated GPU\n"),
                            std::string("Device type: Integrated GPU\n").size());
    require(!ace::internal::parseBenchmarkOutput(missingDeviceType, kTestCommit).valid,
            "missing device type must be rejected");

    // Numeric fields.
    std::string missingMedian = valid;
    missingMedian.replace(missingMedian.find("median=9.50 "), 12, "");
    require(!ace::internal::parseBenchmarkOutput(missingMedian, kTestCommit).valid,
            "output without a median must be rejected");

    std::string nonNumericMedian = valid;
    nonNumericMedian.replace(nonNumericMedian.find("median=9.50"), 11,
                             "median=abc");
    require(!ace::internal::parseBenchmarkOutput(nonNumericMedian, kTestCommit).valid,
            "non-numeric median must be rejected");

    std::string zeroMedian = valid;
    zeroMedian.replace(zeroMedian.find("median=9.50"), 11, "median=0.00");
    require(!ace::internal::parseBenchmarkOutput(zeroMedian, kTestCommit).valid,
            "zero median must be rejected as a broken measurement");

    const std::string cvFullToken = " cv_full=3.2142857142857144%";
    std::string noCvFull = valid;
    noCvFull.erase(noCvFull.find(cvFullToken), cvFullToken.size());
    require(!ace::internal::parseBenchmarkOutput(noCvFull, kTestCommit).valid,
            "numeric cv without cv_full must be rejected");

    std::string noCv = valid;
    noCv.replace(noCv.find("cv=3.21%"), 8, "cv=N/A");
    noCv.erase(noCv.find(cvFullToken), cvFullToken.size());
    const ParsedBenchmark parsedNoCv =
        ace::internal::parseBenchmarkOutput(noCv, kTestCommit);
    require(parsedNoCv.valid && !parsedNoCv.cvAvailable,
            "cv=N/A must parse as available output with an undefined cv");

    // Full-precision decisions: two-decimal display rounding must not move a
    // result across the 5% noise boundary, and the flag must agree with cv_full.
    const auto benchmarkWith = [](const std::string& cvDisplay,
                                  const std::string& cvFull, const bool noise) {
        return validBenchmarkText(kTestCommit, "Production", "Release",
                                  "Turnip Adreno (TM) 618", "0x5143",
                                  "0x06010800", "Integrated GPU", cvDisplay,
                                  cvFull, noise);
    };
    const ParsedBenchmark justAbove =
        ace::internal::parseBenchmarkOutput(benchmarkWith("5.00", "5.004", true),
                                            kTestCommit);
    require(justAbove.valid && justAbove.noiseFlagHigh,
            "cv_full=5.004% with NOISE=HIGH must parse as high noise");
    requireClose(justAbove.cvPercent, 5.004, 1.0e-12,
                 "machine decisions must use cv_full, not cv=5.00");
    require(!ace::internal::parseBenchmarkOutput(
                 benchmarkWith("5.00", "5.00", true), kTestCommit).valid,
            "cv=5.00% with NOISE=HIGH is contradictory and must be rejected");
    require(!ace::internal::parseBenchmarkOutput(
                 benchmarkWith("5.00", "5.004", false), kTestCommit).valid,
            "cv_full=5.004% without NOISE=HIGH is contradictory and must be rejected");
    const ParsedBenchmark justBelow =
        ace::internal::parseBenchmarkOutput(benchmarkWith("5.00", "4.999", false),
                                            kTestCommit);
    require(justBelow.valid && !justBelow.noiseFlagHigh,
            "cv_full=4.999% must remain below the noise threshold");
    for (const std::string invalidFull : {"nan", "inf", "-1.00", "abc", ""}) {
        require(!ace::internal::parseBenchmarkOutput(
                     benchmarkWith("5.00", invalidFull, false), kTestCommit).valid,
                "cv_full='" + invalidFull + "' must be rejected");
    }
}

void testPlan() {
    const std::vector<CampaignRun> plan = ace::internal::planCampaign(
        "matmul-register2x16", "matmul-tiled-16-baseline", {256}, 5);
    require(plan.size() == 10U, "five runs per variant must produce ten processes");

    const std::vector<std::string> expected{
        "matmul-register2x16", "matmul-tiled-16-baseline",
        "matmul-tiled-16-baseline", "matmul-register2x16",
        "matmul-register2x16", "matmul-tiled-16-baseline",
        "matmul-tiled-16-baseline", "matmul-register2x16",
        "matmul-register2x16", "matmul-tiled-16-baseline"};
    for (std::size_t i = 0; i < plan.size(); ++i) {
        require(plan[i].variant == expected[i], "interleaving order must be A-B,B-A,...");
        require(plan[i].order == static_cast<int>(i) + 1,
                "execution order must be 1-based and sequential");
        require(plan[i].shape == 256, "shape must be preserved");
        require(plan[i].runIndex == static_cast<int>(i / 2U),
                "run index must be shared by the pair");
    }

    int countA = 0;
    int countB = 0;
    for (const auto& run : plan) {
        if (run.variant == "matmul-register2x16") ++countA;
        if (run.variant == "matmul-tiled-16-baseline") ++countB;
    }
    require(countA == 5 && countB == 5, "each variant must get five independent runs");

    const std::vector<std::string> twoVariants{"A", "B"};
    const std::vector<CampaignRun> multi = ace::internal::planCampaign(
        twoVariants[0], twoVariants[1], {256, 512}, 2);
    require(multi.size() == 8U, "two shapes with two runs each must produce eight processes");
    require(multi[0].order == 1 && multi[3].order == 4 && multi[4].order == 5,
            "shape blocks must be sequential");
    require(multi[4].shape == 512, "second shape block must use the second shape");
}

CampaignRunRecord makeRecord(const std::string& variant, const int shape,
                             const int runIndex, const int order,
                             const double medianUs, const bool valid) {
    CampaignRunRecord record;
    record.run = {variant, shape, runIndex, order};
    record.exitStatus = valid ? 0 : 1;
    record.parsed = valid;
    record.parse.valid = valid;
    record.parse.medianUs = medianUs;
    record.parse.cvAvailable = true;
    record.parse.cvPercent = 0.0;
    record.parse.iqrAvailable = true;
    record.parse.iqrUs = 0.0;
    record.parse.buildMode = "Production";
    record.parse.commit = "abc";
    return record;
}

void testSummary() {
    const std::string variant = "matmul-register2x16";
    std::vector<CampaignRunRecord> records;
    for (int i = 0; i < 5; ++i) {
        records.push_back(makeRecord(variant, 256, i, i * 2 + 1, 100.0 + i, true));
    }

    const CampaignSummary summary =
        ace::internal::summarizeVariantShape(records, variant, 256, 5);
    require(summary.runsTotal == 5 && summary.runsValid == 5,
            "all five runs must be valid");
    require(summary.medianUs == 102.0, "cross-run median of 100..104 must be 102");
    require(summary.iqrUs == 3.0, "cross-run Tukey IQR of 100..104 must be 3");
    require(summary.cvAvailable, "cross-run cv must be available");
    requireClose(summary.cvPercent, 1.55011, 1.0e-3,
                 "cross-run cv of 100..104 must be about 1.55 percent");
    require(summary.valid, "complete set must be marked valid");

    records.push_back(makeRecord(variant, 256, 5, 11, 0.0, false));
    const CampaignSummary incomplete =
        ace::internal::summarizeVariantShape(records, variant, 256, 6);
    require(incomplete.runsTotal == 6 && incomplete.runsValid == 5,
            "a failed process must lower the valid count");
    require(!incomplete.valid, "a failed process must invalidate the summary");

    const CampaignSummary unplanned =
        ace::internal::summarizeVariantShape(records, variant, 256, 7);
    require(unplanned.runsTotal == 6 && !unplanned.valid,
            "a missing process must invalidate the summary");

    const CampaignSummary empty =
        ace::internal::summarizeVariantShape(records, "unknown", 256, 5);
    require(empty.runsTotal == 0 && empty.runsValid == 0 && !empty.valid,
            "unknown variant must summarize to zero runs");

    // CSV decision fields keep the full cv, not the two-decimal display value.
    CampaignRunRecord precise = makeRecord(variant, 256, 0, 1, 100.0, true);
    precise.parse.cvPercent = 5.004;
    const std::vector<std::string> runRow =
        splitCsv(ace::internal::campaignCsvRow(precise));
    requireClose(csvDouble(runRow[9]), 5.004, 1.0e-12,
                 "per-run CSV must retain the full-precision CV");
    CampaignSummary preciseGroup;
    preciseGroup.runsTotal = 2;
    preciseGroup.runsValid = 2;
    preciseGroup.medianUs = 100.0;
    preciseGroup.iqrUs = 1.0;
    preciseGroup.cvAvailable = true;
    preciseGroup.cvPercent = 4.999;
    preciseGroup.valid = true;
    const std::vector<std::string> statsRow =
        splitCsv(ace::internal::campaignStatsCsvRow(preciseGroup, variant, 256));
    requireClose(csvDouble(statsRow[6]), 4.999, 1.0e-12,
                 "summary CSV must retain the full-precision CV");    require(!empty.cvAvailable, "cv must be unavailable without samples");
}

void testNoisyRunValidity() {
    CampaignRunRecord over = makeRecord("A", 64, 0, 1, 100.0, true);
    over.parse.cvPercent = 5.01;
    require(over.noisy() && !over.valid(),
            "per-process CV above 5% must be NOISE=HIGH and invalid");

    CampaignRunRecord at = makeRecord("A", 64, 1, 2, 101.0, true);
    at.parse.cvPercent = 5.0;
    require(!at.noisy() && at.valid(),
            "per-process CV exactly 5% must remain valid");

    std::vector<CampaignRunRecord> records{over, at};
    const auto summary =
        ace::internal::summarizeVariantShape(records, "A", 64, 2);
    require(summary.runsTotal == 2 && summary.runsValid == 1 &&
                summary.medianUs == 101.0 && !summary.valid,
            "NOISE=HIGH attempt must be excluded from aggregate statistics");
}

std::string fakeBenchBody(const std::string& logPath) {
    return "log=" + ace::internal::shellQuote(logPath) + "\n"
        "echo \"start $1\" >> \"$log\"\n"
        "sleep 0.05\n"
        "case \"$1\" in\n"
        "  *register2x16) median=100.00 ;;\n"
        "  *) median=200.00 ;;\n"
        "esac\n"
        "cat <<EOF\n"
        "ACE P8 kernel benchmark: $1\n"
        "Build mode: Production\n"
        "Build type: Release\n"
        "Commit: " + kBuildCommit + "\n"
        "Device: Turnip Adreno (TM) 618\n"
        "Vendor ID: 0x5143\n"
        "Device ID: 0x06010800\n"
        "Device type: Integrated GPU\n"
        "GPU command interval [us] avg=1.00 median=$median min=1.00 max=1.00 "
        "sd=0.00 cv=0.00% cv_full=0.00% p95=1.00 iqr=0.00\n"
        "EOF\n"
        "echo \"end $1\" >> \"$log\"\n";
}

std::string campaignCommand(const std::string& campaignExe,
                            const std::string& benchPath,
                            const std::string& outputDirectory,
                            const std::string& extra) {
    return ace::internal::shellQuote(campaignExe) + " --bench " +
           ace::internal::shellQuote(benchPath) + " --out " +
           ace::internal::shellQuote(outputDirectory) + ' ' + extra;
}

void testCampaignEndToEnd(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-e2e");
    const fs::path log = base / "order.log";
    const fs::path fake = writeFakeBench(base, "fake-bench.sh", fakeBenchBody(log.string()));
    const fs::path out = base / "results";
    createRequiredSensors(base / "sys");

    const ace::internal::CommandResult run = ace::internal::runCampaignCommand(
        campaignCommand(campaignExe, fake.string(), out.string(),
                        "--shapes 64 --runs 5 --warmup 1 --iterations 2 --sample-ms 10 --sysfs-root " +
                            ace::internal::shellQuote((base / "sys").string()) +
                            " --max-attempts 1 --cooldown-sec 0"));
    require(run.exitStatus == 0, "campaign with a healthy fake benchmark must exit zero");

    int rawA = 0;
    int rawB = 0;
    int rawTotal = 0;
    for (const auto& entry : fs::directory_iterator(out / "raw")) {
        ++rawTotal;
        if (entry.path().filename().string().find("matmul-register2x16") !=
            std::string::npos) {
            ++rawA;
        }
        if (entry.path().filename().string().find("matmul-tiled-16-baseline") !=
            std::string::npos) {
            ++rawB;
        }
    }
    require(rawTotal == 10, "campaign must keep one raw log per process");
    require(rawA == 5 && rawB == 5, "campaign must run five processes per variant");

    const std::vector<std::string> logLines = splitLines(readFile(log));
    require(logLines.size() == 20U, "ten processes must each log start and end");
    const std::vector<std::string> expected{
        "matmul-register2x16", "matmul-tiled-16-baseline",
        "matmul-tiled-16-baseline", "matmul-register2x16",
        "matmul-register2x16", "matmul-tiled-16-baseline",
        "matmul-tiled-16-baseline", "matmul-register2x16",
        "matmul-register2x16", "matmul-tiled-16-baseline"};
    for (std::size_t i = 0; i < logLines.size(); ++i) {
        const bool isStart = i % 2U == 0U;
        const std::string prefix = isStart ? "start " : "end ";
        require(logLines[i] == prefix + expected[i / 2U],
                "processes must run serially in the interleaved A/B order");
    }

    const std::vector<std::string> rows =
        splitLines(readFile(out / "campaign-summary.csv"));
    require(rows.size() == 11U && rows[0].find("variant,shape") == 0,
            "summary CSV must have a header and ten rows");
    for (std::size_t i = 1; i < rows.size(); ++i) {
        const std::vector<std::string> fields = splitCsv(rows[i]);
        require(fields.size() == 15U, "summary rows must have the documented columns");
        require(fields[0] == expected[i - 1U],
                "summary rows must follow the execution order");
        require(fields[1] == "64", "summary rows must carry the shape");
        require(fields[3] == std::to_string(i),
                "summary rows must carry the 1-based execution order");
        require(fields[5] == "0" && fields[6] == "1" && fields[7] == "OK",
                "successful processes must be recorded as valid");
        require(fields[11] == kBuildCommit,
                "summary rows must carry the build commit");
        require(fields[12] == "Production", "summary rows must carry the build mode");
    }

    const std::vector<std::string> stats =
        splitLines(readFile(out / "campaign-stats.csv"));
    require(stats.size() == 3U, "stats CSV must have a header and one row per variant");
    const std::vector<std::string> statsA = splitCsv(stats[1]);
    const std::vector<std::string> statsB = splitCsv(stats[2]);
    require(statsA[0] == "matmul-register2x16" && statsA[1] == "64",
            "stats CSV must identify the variant and shape");
    require(statsA[2] == "5" && statsA[3] == "5", "stats must count five valid runs");
    require(statsA[4] == "100.00", "variant A cross-run median must be 100.00 us");
    requireClose(csvDouble(statsA[6]), 0.0, 0.0,
                 "identical per-process medians must give cv 0");
    require(statsA[7] == "OK", "identical per-process medians must not be noisy");
    require(statsA[8] == "1", "a complete campaign must be marked valid");
    require(statsB[4] == "200.00", "variant B cross-run median must be 200.00 us");
}

void testCampaignNoiseThreshold(const std::string& campaignExe,
                                const std::string& mode,
                                const double expectedCv,
                                const std::string& expectedNoise,
                                const std::string& expectedValid) {
    const fs::path base = makeTempDir("ace-campaign-noise-" + mode);
    const fs::path counter = base / "a-count";
    const std::string body =
        "mode=" + mode + "\n"
        "if [ \"$1\" = matmul-register2x16 ]; then\n"
        "  count=0\n"
        "  if [ -f " + ace::internal::shellQuote(counter.string()) + " ]; then\n"
        "    count=$(cat " + ace::internal::shellQuote(counter.string()) + ")\n"
        "  fi\n"
        "  count=$((count + 1))\n"
        "  echo \"$count\" > " + ace::internal::shellQuote(counter.string()) + "\n"
        "  if [ \"$mode\" = exact ]; then\n"
        "    case \"$count\" in 1|2) median=95.00 ;; 3) median=100.00 ;; 4|5) median=105.00 ;; esac\n"
        "  else\n"
        "    case \"$count\" in 1|2) median=94.00 ;; 3) median=100.00 ;; 4|5) median=106.00 ;; esac\n"
        "  fi\n"
        "else\n"
        "  median=100.00\n"
        "fi\n"
        "cat <<EOF\n"
        "ACE P8 kernel benchmark: $1\n"
        "Build mode: Production\n"
        "Build type: Release\n"
        "Commit: " + kBuildCommit + "\n"
        "Device: Turnip Adreno (TM) 618\n"
        "Vendor ID: 0x5143\n"
        "Device ID: 0x06010800\n"
        "Device type: Integrated GPU\n"
        "GPU command interval [us] avg=100.00 median=$median min=90.00 max=110.00 "
        "sd=5.00 cv=5.00% cv_full=5.00% p95=110.00 iqr=10.00\n"
        "EOF\n";
    const fs::path fake = writeFakeBench(base, "fake-bench.sh", body);
    const fs::path out = base / "results";
    const fs::path fakeSysfs = base / "sys";
    createRequiredSensors(fakeSysfs);
    const ace::internal::CommandResult run = ace::internal::runCampaignCommand(
        campaignCommand(campaignExe, fake.string(), out.string(),
                        "--shapes 64 --runs 5 --warmup 1 --iterations 2 --sample-ms 10 --sysfs-root " +
                            ace::internal::shellQuote(fakeSysfs.string()) +
                        " --max-attempts 1 --cooldown-sec 0"));
    require(run.exitStatus == 0, "noise threshold fake campaign must complete");

    const std::vector<std::string> stats =
        splitLines(readFile(out / "campaign-stats.csv"));
    const std::vector<std::string> fields = splitCsv(stats[1]);
    requireClose(csvDouble(fields[6]), expectedCv, 1.0e-12,
                 "cross-run CV must match the boundary fixture");
    require(fields[7] == expectedNoise, "cross-run noise label must match the threshold");
    require(fields[8] == expectedValid,
            "high-noise results must not be valid for promotion");
}

void testCampaignStopsOnFailure(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-failure");
    const fs::path counter = base / "counter";
    const fs::path fake = writeFakeBench(
        base, "fake-bench.sh",
        "count=0\n"
        "if [ -f " + ace::internal::shellQuote(counter.string()) + " ]; then\n"
        "  count=$(cat " + ace::internal::shellQuote(counter.string()) + ")\n"
        "fi\n"
        "count=$((count + 1))\n"
        "echo \"$count\" > " + ace::internal::shellQuote(counter.string()) + "\n"
        "if [ \"$count\" -eq 3 ]; then\n"
        "  echo \"simulated crash\" >&2\n"
        "  exit 1\n"
        "fi\n"
        "cat <<EOF\n"
        "ACE P8 kernel benchmark: $1\n"
        "Build mode: Production\n"
        "Build type: Release\n"
        "Commit: " + kBuildCommit + "\n"
        "Device: Turnip Adreno (TM) 618\n"
        "Vendor ID: 0x5143\n"
        "Device ID: 0x06010800\n"
        "Device type: Integrated GPU\n"
        "GPU command interval [us] avg=1.00 median=1.00 min=1.00 max=1.00 "
        "sd=0.00 cv=0.00% cv_full=0.00% p95=1.00 iqr=0.00\n"
        "EOF\n");
    const fs::path out = base / "results";

    const ace::internal::CommandResult run = ace::internal::runCampaignCommand(
        campaignCommand(campaignExe, fake.string(), out.string(),
                        "--shapes 64 --runs 2 --warmup 1 --iterations 2 --sample-ms 10"));
    require(run.exitStatus != 0, "a failing benchmark process must fail the campaign");
    require(run.output.find("FAILED") != std::string::npos,
            "failure must be reported clearly");

    int rawTotal = 0;
    int crashLogs = 0;
    for (const auto& entry : fs::directory_iterator(out / "raw")) {
        ++rawTotal;
        if (readFile(entry.path()).find("simulated crash") != std::string::npos) {
            ++crashLogs;
        }
    }
    require(rawTotal == 3, "partial raw results must be kept for completed processes");
    require(crashLogs == 1, "the failed raw log must be kept");

    const std::vector<std::string> rows =
        splitLines(readFile(out / "campaign-summary.csv"));
    require(rows.size() == 4U, "the failed process must still be recorded");
    const std::vector<std::string> failed = splitCsv(rows.back());
    require(failed[5] != "0" && failed[6] == "0",
            "the failed process must be recorded as invalid");

    const std::vector<std::string> stats =
        splitLines(readFile(out / "campaign-stats.csv"));
    require(stats.size() == 3U, "stats must still be written for partial results");
    require(splitCsv(stats[1]).size() == 9U, "stats rows must have the documented columns");
    const std::vector<std::string> incomplete = splitCsv(stats[1]);
    require(incomplete[6].empty() && incomplete[7] == "N/A" &&
                incomplete[8] == "0",
            "undefined cross-run CV must be N/A and invalid for promotion");
}

void testCampaignRetry(const std::string& campaignExe,
                       const bool alwaysNoisy) {
    const fs::path base = makeTempDir(alwaysNoisy
        ? "ace-campaign-retry-exhausted" : "ace-campaign-retry-clean");
    createRequiredSensors(base / "sys");
    const fs::path counter = base / "a-counter";
    const fs::path log = base / "attempts.log";
    const std::string body =
        "count=0\n"
        "if [ -f " + ace::internal::shellQuote(counter.string()) + " ]; then\n"
        "  count=$(cat " + ace::internal::shellQuote(counter.string()) + ")\n"
        "fi\n"
        "if [ \"$1\" = matmul-register2x16 ]; then\n"
        "  count=$((count + 1))\n"
        "  echo \"$count\" > " + ace::internal::shellQuote(counter.string()) + "\n"
        "  if [ \"$count\" -eq 1 ] || [ " +
            std::string(alwaysNoisy ? "1" : "0") +
            " -eq 1 ]; then cv=6.00; noise=' NOISE=HIGH'; else cv=4.00; noise=''; fi\n"
        "  median=100.00\n"
        "else cv=0.00; noise=''; median=200.00; fi\n"
        "echo \"$1 cv=$cv\" >> " + ace::internal::shellQuote(log.string()) + "\n"
        "cat <<EOF\n"
        "ACE P8 kernel benchmark: $1\n"
        "Build mode: Production\n"
        "Build type: Release\n"
        "Commit: " + kBuildCommit + "\n"
        "Device: Turnip Adreno (TM) 618\n"
        "Vendor ID: 0x5143\n"
        "Device ID: 0x06010800\n"
        "Device type: Integrated GPU\n"
        "GPU command interval [us] avg=$median median=$median min=90.00 max=110.00 "
        "sd=1.00 cv=$cv% cv_full=$cv% p95=110.00 iqr=2.00$noise\n"
        "EOF\n";
    const fs::path fake = writeFakeBench(base, "fake-bench.sh", body);
    const fs::path out = base / "results";
    const auto result = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, fake.string(), out.string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 2 --sample-ms 5 "
        "--max-attempts 2 --cooldown-sec 0 --sysfs-root " +
            ace::internal::shellQuote((base / "sys").string())));
    require(result.exitStatus == (alwaysNoisy ? 1 : 0),
            "retry success and retry exhaustion must have explicit exit status");

    const auto attempts = splitLines(readFile(log));
    require(attempts.size() == (alwaysNoisy ? 2U : 3U),
            "noisy candidate retries once; exhausted campaign stops before baseline");
    int rawCount = 0;
    for ([[maybe_unused]] const auto& entry : fs::directory_iterator(out / "raw")) ++rawCount;
    require(rawCount == (alwaysNoisy ? 2 : 3),
            "raw log must exist for each completed independent attempt");

    const auto rows = splitLines(readFile(out / "campaign-summary.csv"));
    require(rows.size() == (alwaysNoisy ? 3U : 4U),
            "CSV must retain attempts and partial evidence on exhaustion");
    const auto firstA = splitCsv(rows[1]);
    require(firstA[4] == "1" && firstA[6] == "0" && firstA[7] == "HIGH" &&
                firstA[14].find("NOISE=HIGH") != std::string::npos,
            "noisy first attempt must be marked invalid with retry reason");
    require(readFile(out / "raw/64-run01-matmul-register2x16-attempt1.log")
                .find("ATTEMPT STATUS: NOISE=HIGH") != std::string::npos,
            "raw attempt output must include the recorded retry reason");
    const auto finalA = splitCsv(rows[2]);
    if (alwaysNoisy) {
        require(finalA[4] == "2" && finalA[6] == "0" && finalA[7] == "HIGH" &&
                    finalA[14].find("retry limit exhausted") != std::string::npos,
                "noisy final retry must fail clearly and remain invalid");
    } else {
        require(finalA[4] == "2" && finalA[6] == "1" && finalA[7] == "OK",
                "clean retry must be accepted as the final valid run");
    }
    const auto stats = splitLines(readFile(out / "campaign-stats.csv"));
    const auto statsA = splitCsv(stats[1]);
    require(statsA[2] == "1" && statsA[3] == (alwaysNoisy ? "0" : "1"),
            "aggregates must count final attempts only, excluding noisy results");
}

void testThermalAbortDuringCooldown(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-cooldown-abort");
    const fs::path sysfs = base / "sys";
    createRequiredSensors(sysfs);
    const fs::path zone = sysfs / "class/thermal/thermal_zone12";
    fs::create_directories(zone);
    std::ofstream(zone / "type") << "gpuss0-thermal\n";
    std::ofstream(zone / "temp") << "64000\n";
    const fs::path fake = writeFakeBench(
        base, "fake-bench.sh",
        "( sleep 0.10; echo 65000 > " +
        ace::internal::shellQuote((zone / "temp").string()) +
        " ) >/dev/null 2>&1 &\n"
        "cat <<EOF\n"
        "ACE P8 kernel benchmark: $1\n"
        "Build mode: Production\n"
        "Build type: Release\n"
        "Commit: " + kBuildCommit + "\n"
        "Device: Turnip Adreno (TM) 618\n"
        "Vendor ID: 0x5143\n"
        "Device ID: 0x06010800\n"
        "Device type: Integrated GPU\n"
        "GPU command interval [us] avg=100.00 median=100.00 min=90.00 max=110.00 "
        "sd=6.00 cv=6.00% cv_full=6.00% p95=110.00 iqr=2.00 NOISE=HIGH\n"
        "EOF\n");
    const auto out = base / "results";
    const auto result = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, fake.string(), out.string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 2 --sample-ms 5 "
        "--max-attempts 2 --cooldown-sec 1 --sysfs-root " +
            ace::internal::shellQuote(sysfs.string())));
    require(result.exitStatus != 0,
            "thermal limit reached during cooldown must stop campaign");
    const auto telemetry = splitLines(readFile(out / "telemetry.csv"));
    bool sawThermal = false;
    for (std::size_t i = 1; i < telemetry.size(); ++i) {
        const auto fields = splitCsv(telemetry[i]);
        if (fields.back().find("gpuss0-thermal reached 65.000 C") != std::string::npos)
            sawThermal = true;
    }
    require(sawThermal, "cooldown thermal abort must preserve telemetry cause");
    require(fs::exists(out / "raw/64-run01-matmul-register2x16-attempt1.log"),
            "thermal-aborted retry must preserve the first attempt raw output");
}

void testTelemetryReaderAndThermalAbort(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-telemetry");
    const fs::path sysfs = base / "sys";
    createRequiredSensors(sysfs);
    const fs::path optionalZone = sysfs / "class/thermal/thermal_zone-optional";
    fs::create_directories(optionalZone);
    std::ofstream(optionalZone / "type") << "aoss0-thermal\n";
    std::ofstream(optionalZone / "temp") << "41000\n";
    const fs::path gpuZone = sysfs / "class/thermal/thermal_zone12";
    const fs::path gpuFreq = sysfs / "class/devfreq/5000000.gpu";
    fs::create_directories(gpuFreq);
    std::ofstream(gpuFreq / "cur_freq") << "300000000\n";
    std::ofstream(gpuZone / "temp") << "64000\n";
    const auto available = ace::internal::readTelemetry(sysfs, "test");
    require(available.temperaturesC.at("gpuss0-thermal") == "64.000",
            "GPU temperature must be read in Celsius");
    require(available.temperaturesC.at("aoss0-thermal") == "41.000",
            "a single non-required telemetry sensor must remain readable");
    require(available.gpuFrequencyHz == "300000000",
            "GPU devfreq cur_freq must be recorded in Hz");
    for (const auto& sensor : ace::internal::requiredThermalSensorNames()) {
        require(available.temperaturesC.at(sensor) != "unavailable",
                "every required sensor must be read individually");
    }
    require(available.timestamp.find('.') != std::string::npos,
            "telemetry timestamp must distinguish samples within one second");
    require(!available.thermalAbort, "below-limit GPU temperature must not abort");

    const fs::path missingCampaignSysfs = base / "sys-missing-campaign";
    createRequiredSensors(missingCampaignSysfs);
    const auto& requiredSensors = ace::internal::requiredThermalSensorNames();
    const auto missingSensor = requiredSensors.front();
    const fs::path missingZone = missingCampaignSysfs / "class/thermal" /
        ("thermal_zone" + std::to_string(static_cast<std::size_t>(std::distance(
            requiredSensors.begin(),
            std::find(requiredSensors.begin(), requiredSensors.end(), missingSensor)))));
    fs::remove(missingZone / "temp");
    const fs::path notStarted = base / "must-not-start";
    const fs::path neverRunBench = writeFakeBench(
        base, "never-run.sh",
        "echo started > " + ace::internal::shellQuote(notStarted.string()) + "\n");
    const auto missingCampaign = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, neverRunBench.string(), (base / "missing-results").string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sysfs-root " +
            ace::internal::shellQuote(missingCampaignSysfs.string())));
    require(missingCampaign.exitStatus != 0 && !fs::exists(notStarted),
            "campaign must abort before starting benchmark when a required sensor is missing");

    const auto checkInvalidCoverage = [&](const std::string& name,
                                          const std::string& mode) {
        const fs::path fixture = base / ("sys-" + mode);
        createRequiredSensors(fixture);
        const fs::path zone = fixture / "class/thermal" /
            ("thermal_zone" + std::to_string(
                static_cast<std::size_t>(std::distance(
                    ace::internal::requiredThermalSensorNames().begin(),
                    std::find(ace::internal::requiredThermalSensorNames().begin(),
                              ace::internal::requiredThermalSensorNames().end(), name)))));
        const fs::path temp = zone / "temp";
        if (mode == "missing") fs::remove(temp);
        else if (mode == "unreadable") {
            fs::remove(temp);
            fs::create_directory(temp);
        } else {
            std::ofstream(temp) << "37000abc\n";
        }
        const auto sample = ace::internal::readTelemetry(fixture, "test");
        require(sample.thermalAbort,
                "missing, unreadable, and invalid required sensors must abort");
        require(sample.temperaturesC.at(name) == "unavailable",
                "telemetry must identify each unavailable required sensor");
    };
    for (const auto& sensor : ace::internal::requiredThermalSensorNames()) {
        checkInvalidCoverage(sensor, "missing");
        checkInvalidCoverage(sensor, "unreadable");
        checkInvalidCoverage(sensor, "invalid");
    }

    const fs::path duplicateSysfs = base / "sys-duplicate";
    createRequiredSensors(duplicateSysfs);
    const fs::path duplicateZone = duplicateSysfs / "class/thermal/thermal_zone-extra";
    fs::create_directories(duplicateZone);
    std::ofstream(duplicateZone / "type") << "gpuss0-thermal\n";
    std::ofstream(duplicateZone / "temp") << "40000\n";
    const auto duplicate = ace::internal::readTelemetry(duplicateSysfs, "test");
    require(duplicate.thermalAbort &&
                duplicate.abortReason.find("duplicate thermal zone type: gpuss0-thermal") !=
                    std::string::npos,
            "duplicate required sensor types must abort");

    const fs::path duplicateTelemetrySysfs = base / "sys-duplicate-telemetry";
    createRequiredSensors(duplicateTelemetrySysfs);
    for (const auto& item : std::vector<std::pair<std::string, std::string>>{
             {"thermal_zone-extra", "41000"},
             {"thermal_zone-extra2", "42000"}}) {
        const fs::path zone = duplicateTelemetrySysfs / "class/thermal" / item.first;
        fs::create_directories(zone);
        std::ofstream(zone / "type") << "aoss0-thermal\n";
        std::ofstream(zone / "temp") << item.second << '\n';
    }
    const auto duplicateTelemetry =
        ace::internal::readTelemetry(duplicateTelemetrySysfs, "test");
    require(duplicateTelemetry.thermalAbort &&
                duplicateTelemetry.abortReason.find(
                    "duplicate thermal zone type: aoss0-thermal") != std::string::npos,
            "duplicate non-required telemetry sensor types must abort");

    const fs::path duplicateExtraSysfs = base / "sys-duplicate-extra";
    createRequiredSensors(duplicateExtraSysfs);
    const fs::path duplicateExtraZone =
        duplicateExtraSysfs / "class/thermal/thermal_zone-extra";
    fs::create_directories(duplicateExtraZone);
    std::ofstream(duplicateExtraZone / "type") << "unlisted-zone\n";
    std::ofstream(duplicateExtraZone / "temp") << "40000\n";
    const fs::path duplicateExtraZone2 =
        duplicateExtraSysfs / "class/thermal/thermal_zone-extra2";
    fs::create_directories(duplicateExtraZone2);
    std::ofstream(duplicateExtraZone2 / "type") << "unlisted-zone\n";
    std::ofstream(duplicateExtraZone2 / "temp") << "40000\n";
    const auto duplicateExtra = ace::internal::readTelemetry(duplicateExtraSysfs, "test");
    require(duplicateExtra.thermalAbort &&
                duplicateExtra.abortReason.find(
                    "duplicate thermal zone type: unlisted-zone") != std::string::npos,
            "duplicate unlisted sensor types must be rejected as ambiguous");

    const fs::path duplicateCampaignSysfs = base / "sys-duplicate-campaign";
    createRequiredSensors(duplicateCampaignSysfs);
    for (const char* zoneName : {"thermal_zone-extra", "thermal_zone-extra2"}) {
        const fs::path zone = duplicateCampaignSysfs / "class/thermal" / zoneName;
        fs::create_directories(zone);
        std::ofstream(zone / "type") << "aoss0-thermal\n";
        std::ofstream(zone / "temp") << "40000\n";
    }
    const fs::path duplicateNotStarted = base / "duplicate-must-not-start";
    const fs::path duplicateBench = writeFakeBench(
        base, "duplicate-never-run.sh",
        "echo started > " + ace::internal::shellQuote(duplicateNotStarted.string()) + "\n");
    const auto duplicateCampaign = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, duplicateBench.string(), (base / "duplicate-results").string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sysfs-root " +
            ace::internal::shellQuote(duplicateCampaignSysfs.string())));
    require(duplicateCampaign.exitStatus != 0 && !fs::exists(duplicateNotStarted) &&
                duplicateCampaign.output.find("duplicate thermal zone type: aoss0-thermal") !=
                    std::string::npos,
            "campaign must abort on a duplicate before starting the benchmark");

    const fs::path extraSysfs = base / "sys-extra";
    createRequiredSensors(extraSysfs);
    const fs::path extraZone = extraSysfs / "class/thermal/thermal_zone-extra";
    fs::create_directories(extraZone);
    std::ofstream(extraZone / "type") << "non-required-sensor\n";
    std::ofstream(extraZone / "temp") << "37000abc\n";
    require(!ace::internal::readTelemetry(extraSysfs, "test").thermalAbort,
            "unknown non-required sensors must not fail coverage");

    const fs::path batteryHotSysfs = base / "sys-battery-hot";
    createRequiredSensors(batteryHotSysfs);
    const auto& required = ace::internal::requiredThermalSensorNames();
    const auto batteryIndex = static_cast<std::size_t>(std::distance(
        required.begin(), std::find(required.begin(), required.end(), "battery")));
    std::ofstream(batteryHotSysfs / "class/thermal" /
                  ("thermal_zone" + std::to_string(batteryIndex)) / "temp")
        << "60000\n";
    const auto batteryHot = ace::internal::readTelemetry(batteryHotSysfs, "test");
    require(batteryHot.thermalAbort &&
                batteryHot.abortReason.find("battery reached 60.000 C") !=
                    std::string::npos,
            "battery abort threshold must remain 60 C");

    auto reference = available;
    reference.temperaturesC["gpuss0-thermal"] = "40.000";
    auto withinDrift = reference;
    withinDrift.temperaturesC["gpuss0-thermal"] = "43.000";
    require(ace::internal::temperatureDriftIssue(reference, withinDrift).empty(),
            "exactly 3 C start drift must be allowed");
    withinDrift.temperaturesC["gpuss0-thermal"] = "43.001";
    require(!ace::internal::temperatureDriftIssue(reference, withinDrift).empty(),
            "more than 3 C start drift must be rejected");
    withinDrift.temperaturesC["gpuss0-thermal"] = "40.000";
    withinDrift.temperaturesC["gpuss0-thermal"] = "unavailable";
    require(!ace::internal::temperatureDriftIssue(reference, withinDrift).empty(),
            "sensor availability change must fail closed");

    const fs::path fake = writeFakeBench(
        base, "long-bench.sh",
        "if [ \"$ACE_CAMPAIGN_ABORT_TEST\" != 1 ]; then exit 91; fi\n"
        "echo \"started\" > " + ace::internal::shellQuote((base / "started").string()) + "\n"
        "sleep 5\n"
        "echo \"finished\"\n");
    const fs::path out = base / "campaign";
    const std::string oldAbort = std::getenv("ACE_CAMPAIGN_ABORT_TEST") == nullptr
        ? "" : std::getenv("ACE_CAMPAIGN_ABORT_TEST");
    ::setenv("ACE_CAMPAIGN_ABORT_TEST", "1", 1);
    std::thread heat([&] {
        while (!fs::exists(base / "started")) std::this_thread::sleep_for(
            std::chrono::milliseconds(10));
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::ofstream(gpuZone / "temp") << "65000\n";
    });
    const std::string command = campaignCommand(
        campaignExe, fake.string(), out.string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 25 --sysfs-root " +
            ace::internal::shellQuote(sysfs.string()));
    const ace::internal::CommandResult run = ace::internal::runCampaignCommand(command);
    heat.join();
    if (oldAbort.empty()) ::unsetenv("ACE_CAMPAIGN_ABORT_TEST");
    else ::setenv("ACE_CAMPAIGN_ABORT_TEST", oldAbort.c_str(), 1);
    require(run.exitStatus != 0, "thermal threshold crossing must abort campaign");
    require(run.output.find("THERMAL ABORT") != std::string::npos,
            "thermal abort reason must be reported");

    const std::vector<std::string> telemetry =
        splitLines(readFile(out / "telemetry.csv"));
    require(telemetry.size() >= 4U, "before/during/after telemetry must be recorded");
    require(telemetry.front().find("timestamp,phase") == 0,
            "telemetry CSV header must be present");
    bool sawDuring = false;
    bool sawAfter = false;
    bool sawAbort = false;
    for (std::size_t i = 1; i < telemetry.size(); ++i) {
        const auto fields = splitCsv(telemetry[i]);
        if (fields[1] == "during") sawDuring = true;
        if (fields[1] == "after") sawAfter = true;
        if (fields.back().find("gpuss0-thermal reached 65.000 C") != std::string::npos) {
            sawAbort = true;
        }
    }
    require(sawDuring && sawAfter && sawAbort,
            "telemetry must retain the during sample and thermal abort cause");
    const std::vector<std::string> summary =
        splitLines(readFile(out / "campaign-summary.csv"));
    require(summary.size() == 2U && splitCsv(summary[1])[6] == "0",
            "thermal-aborted run must be retained as invalid in summary");
}

void testCallbackExceptionCleanup() {
    bool caught = false;
    int callbacks = 0;
    try {
        ace::internal::runMonitoredCampaignCommand(
            "printf partial; sleep 10",
            [&callbacks](const std::string&) -> ace::internal::TelemetrySample {
                if (++callbacks > 1) throw std::runtime_error("callback sentinel");
                return {};
            }, 10);
    } catch (const ace::internal::MonitoredCommandException& error) {
        caught = true;
        require(error.partial().output.find("partial") != std::string::npos,
                "callback exception must retain output collected before cleanup");
        bool original = false;
        try { error.rethrowOriginal(); }
        catch (const std::runtime_error& cause) {
            original = std::string(cause.what()) == "callback sentinel";
        }
        require(original, "callback exception must remain the primary exception");
    }
    require(caught, "callback exception must propagate with cleanup metadata");
}

void testWaitSignalAndGroupSetupErrors() {
    auto& hooks = ace::internal::campaignSyscallHooks();
    const auto savedWait = hooks.waitpid;
    const auto savedKill = hooks.kill;
    const auto savedSetpgid = hooks.setpgid;
    const auto savedGetpgid = hooks.getpgid;
    const auto savedPipe = hooks.pipe;
    {
        bool injected = false;
        hooks.waitpid = [&](pid_t pid, int* status, int options) {
            if (!injected) { injected = true; errno = EIO; return static_cast<pid_t>(-1); }
            return ::waitpid(pid, status, options);
        };
        int calls = 0;
        try {
            ace::internal::runMonitoredCampaignCommand("sleep 1", [&](const std::string&) {
                if (++calls == 1) throw std::runtime_error("trigger cleanup");
                return ace::internal::TelemetrySample{};
            }, 10);
        } catch (const ace::internal::MonitoredCommandException& error) {
            require(error.cleanupError().find("waitpid") != std::string::npos,
                    "non-EINTR wait error must be reported");
        }
        hooks.waitpid = savedWait;
    }
    {
        bool injected = false;
        hooks.kill = [&](pid_t pid, int signal) {
            if (signal == SIGTERM) { injected = true; errno = EPERM; return -1; }
            return ::kill(pid, signal);
        };
        int calls = 0;
        try {
            ace::internal::runMonitoredCampaignCommand("sleep 1", [&](const std::string&) {
                if (++calls == 1) throw std::runtime_error("trigger signal cleanup");
                return ace::internal::TelemetrySample{};
            }, 10);
        } catch (const ace::internal::MonitoredCommandException& error) {
            require(error.cleanupError().find("SIGTERM") != std::string::npos,
                    "signal failure must be reported while kill fallback proceeds");
        }
        require(injected, "SIGTERM injection must be exercised");
        hooks.kill = savedKill;
    }
    {
        hooks.setpgid = [](pid_t, pid_t) { errno = EPERM; return -1; };
        hooks.getpgid = [](pid_t) { errno = ESRCH; return static_cast<pid_t>(-1); };
        bool failed = false;
        try {
            ace::internal::runMonitoredCampaignCommand("sleep 1",
                [](const std::string&) { return ace::internal::TelemetrySample{}; }, 10);
        } catch (const ace::internal::MonitoredCommandException& error) {
            failed = true;
            require(error.partial().childReaped && !error.partial().childRunning,
                    "setpgid failure must reap the direct child");
            require(error.cleanupError().empty(),
                    "successful setup-failure cleanup must not report cleanup errors");
            bool original = false;
            try { error.rethrowOriginal(); }
            catch (const std::runtime_error& cause) {
                original = std::string(cause.what()).find("process group") !=
                           std::string::npos;
            }
            require(original, "setpgid failure must remain the primary exception");
        }
        require(failed, "setpgid failure must terminate/reap and report setup failure");
        hooks.setpgid = savedSetpgid;
        hooks.getpgid = savedGetpgid;
    }
    {
        bool injectedWait = false;
        hooks.waitpid = [&](pid_t pid, int* status, int options) {
            if (!injectedWait) { injectedWait = true; errno = EIO; return static_cast<pid_t>(-1); }
            return ::waitpid(pid, status, options);
        };
        hooks.setpgid = [](pid_t, pid_t) { errno = EPERM; return -1; };
        hooks.getpgid = [](pid_t) { errno = ESRCH; return static_cast<pid_t>(-1); };
        bool reported = false;
        try {
            ace::internal::runMonitoredCampaignCommand("sleep 1",
                [](const std::string&) { return ace::internal::TelemetrySample{}; }, 10);
        } catch (const ace::internal::MonitoredCommandException& error) {
            reported = true;
            require(error.partial().childRunning && !error.partial().childReaped,
                    "non-EINTR setup wait error must report an explicitly unreaped child");
            require(error.cleanupError().find("waitpid") != std::string::npos,
                    "non-EINTR setup wait error must stay visible as cleanup diagnostics");
            bool original = false;
            try { error.rethrowOriginal(); }
            catch (const std::runtime_error& cause) {
                original = std::string(cause.what()).find("process group") !=
                           std::string::npos;
            }
            require(original, "setup failure must remain primary over cleanup diagnostics");
        }
        require(injectedWait && reported,
                "setpgid failure must exercise the non-EINTR wait path");
        hooks.waitpid = savedWait;
        hooks.setpgid = savedSetpgid;
        hooks.getpgid = savedGetpgid;
        int status = 0;
        while (::waitpid(-1, &status, 0) < 0 && errno == EINTR) {}
    }
    {
        hooks.waitpid = [](pid_t, int*, int) {
            errno = ECHILD;
            return static_cast<pid_t>(-1);
        };
        const auto result = ace::internal::runMonitoredCampaignCommand("true",
            [](const std::string&) { return ace::internal::TelemetrySample{}; }, 10);
        require(!result.childRunning && !result.childReaped,
                "ECHILD must be reported as an unreaped child");
        require(result.cleanupError.find("ECHILD") != std::string::npos,
                "ECHILD must remain visible in cleanup diagnostics");
        require(result.exitStatus == -1,
                "ECHILD must not fabricate a successful exit status");
        hooks.waitpid = savedWait;
        int status = 0;
        while (::waitpid(-1, &status, 0) < 0 && errno == EINTR) {}
    }
    {
        bool injectedWait = false;
        bool failOnce = false;
        bool callbackReached = false;
        hooks.waitpid = [&](pid_t pid, int* status, int options) {
            if (!failOnce) {
                failOnce = true; injectedWait = true; errno = EIO; return static_cast<pid_t>(-1);
            }
            return ::waitpid(pid, status, options);
        };
        hooks.setpgid = savedSetpgid;
        hooks.getpgid = savedGetpgid;
        bool waitFailurePropagated = false;
        try {
            ace::internal::runMonitoredCampaignCommand(
                "sleep 0.1", [&](const std::string&) {
                    callbackReached = true;
                    return ace::internal::TelemetrySample{};
                }, 10);
        } catch (const ace::internal::MonitoredCommandException& error) {
            waitFailurePropagated = true;
            require(error.partial().childReaped && !error.partial().childRunning,
                    "transient non-EINTR wait error must recover and reap child");
            bool originalWaitError = false;
            try { error.rethrowOriginal(); }
            catch (const std::runtime_error& original) {
                originalWaitError = std::string(original.what()).find("waitpid failed") != std::string::npos;
            }
            require(originalWaitError,
                    "original non-EINTR wait error must remain primary");
        } catch (const std::runtime_error& error) {
            require(std::string(error.what()).find("waitpid failed") != std::string::npos,
                    "waitpid failure must remain the primary exception");
            waitFailurePropagated = true;
        }
        require(waitFailurePropagated,
                "non-EINTR wait error must be propagated after cleanup");
        require(injectedWait && callbackReached,
                "non-EINTR wait injection must occur after child start");
        hooks.waitpid = savedWait;
        hooks.setpgid = savedSetpgid;
        hooks.getpgid = savedGetpgid;
    }
    {
        hooks.pipe = [](int*) { errno = EMFILE; return -1; };
        const auto result = ace::internal::runMonitoredCampaignCommand("true",
            [](const std::string&) { return ace::internal::TelemetrySample{}; });
        require(result.exitStatus == -1,
                "pipe setup failure must be returned without creating a child");
        hooks.pipe = savedPipe;
    }
}

void testParentSignalKillsDescendant(const int signal, const std::string& label) {
    const fs::path base = makeTempDir("ace-campaign-parent-signal-" + label);
    const fs::path pidFile = base / "descendant.pid";
    const fs::path ready = base / "ready";
    const fs::path script = writeFakeBench(
        base, "tree.sh", "sleep 30 &\necho $! > " +
            ace::internal::shellQuote(pidFile.string()) + "\necho ready > " +
            ace::internal::shellQuote(ready.string()) + "\nwait\n");
    int resultPipe[2];
    require(::pipe(resultPipe) == 0, "test result pipe must open");
    const pid_t parent = ::fork();
    require(parent >= 0, "test fork must succeed");
    if (parent == 0) {
        ::close(resultPipe[0]);
        ace::internal::installCampaignSignalHandlers();
        try {
            ace::internal::runMonitoredCampaignCommand(
                ace::internal::shellQuote(script.string()),
                [](const std::string&) { return ace::internal::TelemetrySample{}; }, 10);
        } catch (const std::exception&) {}
        ::close(resultPipe[1]);
        _exit(0);
    }
    for (int i = 0; i < 500 && !fs::exists(ready); ++i) ::usleep(10000);
    require(fs::exists(ready) && fs::exists(pidFile),
            label + " descendant fixture must start");
    std::ifstream pidInput(pidFile);
    pid_t descendant = -1;
    pidInput >> descendant;
    require(descendant > 0, label + " descendant pid must be recorded");
    require(::kill(parent, signal) == 0, "parent " + label + " must be delivered");
    ::close(resultPipe[1]);
    pollfd resultReady{resultPipe[0], POLLHUP, 0};
    require(::poll(&resultReady, 1, 3000) > 0,
            "parent " + label + " must be consumed and cleanup completed");
    ::close(resultPipe[0]);
    int status = 0;
    while (::waitpid(parent, &status, 0) < 0 && errno == EINTR) {}
    bool gone = false;
    for (int i = 0; i < 100; ++i) {
        if (::kill(descendant, 0) != 0 && errno == ESRCH) { gone = true; break; }
        ::usleep(10000);
    }
    require(gone, "parent " + label + " must terminate process-group descendants");
}

void testCampaignAppendFailurePreservesPartial(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-disk-failure");
    const fs::path sysfs = base / "sys";
    createRequiredSensors(sysfs);
    const fs::path fake = writeFakeBench(
        base, "output.sh", "echo 'benchmark output marker'\nexit 0\n");
    const fs::path out = base / "results";
    ::setenv("ACE_CAMPAIGN_FAIL_SUMMARY_WRITE", "1", 1);
    const auto result = ace::internal::runCampaignCommand(
        campaignCommand(campaignExe, fake.string(), out.string(),
            "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sysfs-root " +
                ace::internal::shellQuote(sysfs.string())) + " 2>&1");
    ::unsetenv("ACE_CAMPAIGN_FAIL_SUMMARY_WRITE");
    require(result.exitStatus != 0, "summary append failure must fail campaign");
    require(result.output.find("injected SUMMARY WRITE failure") != std::string::npos,
            "summary append hook must be consumed at the intended stage");
    bool rawRetained = false;
    for (const auto& entry : fs::directory_iterator(out / "raw")) {
        if (readFile(entry.path()).find("benchmark output marker") != std::string::npos)
            rawRetained = true;
    }
    require(rawRetained, "summary append failure must preserve raw partial output");
    const auto summary = splitLines(readFile(out / "campaign-summary.csv"));
    require(summary.size() == 2U &&
                summary[0] == headerLine(ace::internal::campaignCsvHeader()),
            "summary append failure must finalize a valid header and the failed row");
    const auto stats = splitLines(readFile(out / "campaign-stats.csv"));
    require(stats.size() == 3U &&
                stats[0] == headerLine(ace::internal::campaignStatsCsvHeader()),
            "summary append failure must finalize valid stats evidence");
}

void testCampaignTelemetryFailurePreservesPartial(const std::string& campaignExe) {
    const fs::path base = makeTempDir("ace-campaign-telemetry-failure");
    const fs::path sysfs = base / "sys";
    createRequiredSensors(sysfs);
    const fs::path fake = writeFakeBench(
        base, "output.sh", "echo 'telemetry exception output'\nsleep 2\n");
    const fs::path out = base / "results";
    const std::string old = std::getenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY") == nullptr
        ? "" : std::getenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY");
    ::setenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY", "1", 1);
    const auto result = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, fake.string(), out.string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 500 --sysfs-root " +
            ace::internal::shellQuote(sysfs.string())) + " 2>&1");
    if (old.empty()) ::unsetenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY");
    else ::setenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY", old.c_str(), 1);
    require(result.exitStatus != 0, "telemetry callback failure must fail campaign");
    require(result.output.find("Campaign error: injected telemetry failure") !=
                std::string::npos,
            "the original telemetry exception must stay primary at the CLI");
    const auto stats = splitLines(readFile(out / "campaign-stats.csv"));
    require(stats.size() == 3U &&
                stats[0] == headerLine(ace::internal::campaignStatsCsvHeader()),
            "telemetry callback failure must finalize valid partial stats");
    bool rawRetained = false;
    for (const auto& entry : fs::directory_iterator(out / "raw")) {
        if (readFile(entry.path()).find("telemetry exception output") != std::string::npos)
            rawRetained = true;
    }
    require(rawRetained, "telemetry callback failure must retain child output");
}

void testEveryIoStage(const std::string& campaignExe) {
    const std::vector<std::string> stages{
        "SUMMARY_HEADER", "TELEMETRY_HEADER", "TELEMETRY_before",
        "TELEMETRY_during", "TELEMETRY_after", "RAW", "SUMMARY", "STATS"};
    const std::vector<std::string> operations{"OPEN", "WRITE", "FLUSH", "CLOSE"};
    for (const auto& stage : stages) {
        for (const auto& operation : operations) {
            const fs::path base = makeTempDir("ace-campaign-io-matrix");
            const fs::path sysfs = base / "sys";
            createRequiredSensors(sysfs);
            const fs::path fake = writeFakeBench(
                base, "output.sh", "echo 'io matrix output'\nsleep 1\n");
            const fs::path out = base / "results";
            const std::string variable = "ACE_CAMPAIGN_FAIL_" + stage + "_" + operation;
            ::setenv(variable.c_str(), "1", 1);
            const auto result = ace::internal::runCampaignCommand(campaignCommand(
                campaignExe, fake.string(), out.string(),
                "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 10 --sysfs-root " +
                    ace::internal::shellQuote(sysfs.string())));
            ::unsetenv(variable.c_str());
            require(result.exitStatus != 0, "injected I/O stage must fail campaign");
            const bool abortedBeforeRun =
                stage == "SUMMARY_HEADER" || stage == "TELEMETRY_HEADER";
            const auto summaryLines =
                splitLines(readFile(out / "campaign-summary.csv"));
            require(!summaryLines.empty() &&
                        summaryLines[0] == headerLine(ace::internal::campaignCsvHeader()),
                    "finalization must leave a valid summary header");
            require(summaryLines.size() == (abortedBeforeRun ? 1U : 2U),
                    "a failed run must remain recorded in the summary");
            const auto statsLines =
                splitLines(readFile(out / "campaign-stats.csv"));
            require(statsLines.size() == 3U &&
                        statsLines[0] == headerLine(ace::internal::campaignStatsCsvHeader()),
                    "finalization must leave a valid stats header and aggregate rows");
            const auto telemetryLines =
                splitLines(readFile(out / "telemetry.csv"));
            require(!telemetryLines.empty() &&
                        telemetryLines[0] ==
                            headerLine(ace::internal::telemetryCsvHeader()),
                    "finalization must leave a valid telemetry header");
            if (!abortedBeforeRun) {
                bool rawRetained = false;
                for (const auto& entry : fs::directory_iterator(out / "raw")) {
                    if (fs::file_size(entry.path()) > 0) rawRetained = true;
                }
                require(rawRetained, "failed run must retain non-empty raw evidence");
            }
        }
    }

    const fs::path base = makeTempDir("ace-campaign-mkdir-failure");
    const fs::path fake = writeFakeBench(base, "noop.sh", "exit 0\n");
    const fs::path out = base / "results";
    ::setenv("ACE_CAMPAIGN_FAIL_MKDIR", "1", 1);
    const auto result = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, fake.string(), out.string(), "--shapes 64 --runs 1"));
    ::unsetenv("ACE_CAMPAIGN_FAIL_MKDIR");
    require(result.exitStatus != 0 && !fs::exists(out / "campaign-stats.csv"),
            "directory creation failure must report inability to persist stats");

    const fs::path coolBase = makeTempDir("ace-campaign-cooldown-io-failure");
    const fs::path coolSysfs = coolBase / "sys";
    createRequiredSensors(coolSysfs);
    const fs::path coolCounter = coolBase / "counter";
    const fs::path coolBench = writeFakeBench(coolBase, "noisy.sh",
        "count=0; [ -f " + ace::internal::shellQuote(coolCounter.string()) +
        " ] && count=$(cat " + ace::internal::shellQuote(coolCounter.string()) + ")\n"
        "if [ \"$1\" = matmul-register2x16 ]; then count=$((count+1)); echo $count > " +
        ace::internal::shellQuote(coolCounter.string()) + "; cv=6.00; noise=' NOISE=HIGH'; else cv=0.00; noise=''; fi\n"
        "echo \"ACE P8 kernel benchmark: $1\nBuild mode: Production\nBuild type: Release\nCommit: " + kBuildCommit + "\nDevice: Turnip Adreno (TM) 618\nVendor ID: 0x5143\nDevice ID: 0x06010800\nDevice type: Integrated GPU\nGPU command interval [us] avg=1.00 median=1.00 min=1.00 max=1.00 sd=1.00 cv=$cv% cv_full=$cv% p95=1.00 iqr=1.00$noise\"\n");
    const fs::path coolOut = coolBase / "results";
    ::setenv("ACE_CAMPAIGN_FAIL_TELEMETRY_READ_COOLDOWN", "1", 1);
    const auto coolResult = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, coolBench.string(), coolOut.string(),
        "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 10 --max-attempts 2 --cooldown-sec 1 --sysfs-root " +
            ace::internal::shellQuote(coolSysfs.string())));
    ::unsetenv("ACE_CAMPAIGN_FAIL_TELEMETRY_READ_COOLDOWN");
    require(coolResult.exitStatus != 0 &&
                firstLine(readFile(coolOut / "campaign-stats.csv")) ==
                    headerLine(ace::internal::campaignStatsCsvHeader()),
            "cooldown telemetry read failure must preserve valid stats evidence");

    for (const auto& operation : operations) {
        const fs::path coolBase2 =
            makeTempDir("ace-campaign-cooldown-telemetry-" + operation);
        const fs::path coolSysfs2 = coolBase2 / "sys";
        createRequiredSensors(coolSysfs2);
        const fs::path coolCounter2 = coolBase2 / "counter";
        const fs::path coolBench2 = writeFakeBench(coolBase2, "noisy.sh",
            "count=0; [ -f " + ace::internal::shellQuote(coolCounter2.string()) +
            " ] && count=$(cat " + ace::internal::shellQuote(coolCounter2.string()) + ")\n"
            "if [ \"$1\" = matmul-register2x16 ]; then count=$((count+1)); echo $count > " +
            ace::internal::shellQuote(coolCounter2.string()) + "; cv=6.00; noise=' NOISE=HIGH'; else cv=0.00; noise=''; fi\n"
            "echo \"ACE P8 kernel benchmark: $1\nBuild mode: Production\nBuild type: Release\nCommit: " + kBuildCommit + "\nDevice: Turnip Adreno (TM) 618\nVendor ID: 0x5143\nDevice ID: 0x06010800\nDevice type: Integrated GPU\nGPU command interval [us] avg=1.00 median=1.00 min=1.00 max=1.00 sd=1.00 cv=$cv% cv_full=$cv% p95=1.00 iqr=1.00$noise\"\n");
        const fs::path coolOut2 = coolBase2 / "results";
        const std::string variable =
            "ACE_CAMPAIGN_FAIL_TELEMETRY_cooldown_" + operation;
        ::setenv(variable.c_str(), "1", 1);
        const auto cooldownResult = ace::internal::runCampaignCommand(campaignCommand(
            campaignExe, coolBench2.string(), coolOut2.string(),
            "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 10 "
            "--max-attempts 2 --cooldown-sec 1 --sysfs-root " +
                ace::internal::shellQuote(coolSysfs2.string())) + " 2>&1");
        ::unsetenv(variable.c_str());
        require(cooldownResult.exitStatus != 0,
                "cooldown telemetry " + operation + " failure must fail campaign");
        require(cooldownResult.output.find(
                    "injected TELEMETRY_cooldown " + operation + " failure") !=
                    std::string::npos,
                "cooldown telemetry " + operation + " hook must be consumed");
        require(firstLine(readFile(coolOut2 / "campaign-stats.csv")) ==
                    headerLine(ace::internal::campaignStatsCsvHeader()),
                "cooldown telemetry " + operation +
                    " failure must preserve valid stats evidence");
    }

    const std::vector<std::string> readStages{
        "ACE_CAMPAIGN_FAIL_TELEMETRY_READ_BEFORE",
        "ACE_CAMPAIGN_FAIL_TELEMETRY_READ_AFTER",
        "ACE_CAMPAIGN_FAIL_TELEMETRY_READ_COOLDOWN"};
    for (const auto& variable : readStages) {
        const fs::path testBase = makeTempDir("ace-campaign-telemetry-read-failure");
        const fs::path testSysfs = testBase / "sys";
        createRequiredSensors(testSysfs);
        const fs::path testBench = writeFakeBench(testBase, "bench.sh",
            "echo 'read failure child output'\n");
        const fs::path testOut = testBase / "results";
        ::setenv(variable.c_str(), "1", 1);
        const auto outcome = ace::internal::runCampaignCommand(campaignCommand(
            campaignExe, testBench.string(), testOut.string(),
            "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sysfs-root " +
                ace::internal::shellQuote(testSysfs.string())) + " 2>&1");
        ::unsetenv(variable.c_str());
        require(outcome.exitStatus != 0 &&
                    firstLine(readFile(testOut / "campaign-stats.csv")) ==
                        headerLine(ace::internal::campaignStatsCsvHeader()),
                "telemetry read exception must enter finalization with valid stats");
    }
}

void testFinalizationFailures(const std::string& campaignExe) {
    struct Case {
        const char* trigger;
        const char* finalize;
    };
    const std::vector<Case> cases{
        {"ACE_CAMPAIGN_FAIL_SUMMARY_HEADER_WRITE",
         "ACE_CAMPAIGN_FAIL_FINALIZE_SUMMARY_HEADER_OPEN"},
        {"ACE_CAMPAIGN_FAIL_TELEMETRY_HEADER_WRITE",
         "ACE_CAMPAIGN_FAIL_FINALIZE_TELEMETRY_HEADER_OPEN"},
        {"ACE_CAMPAIGN_FAIL_RAW_WRITE",
         "ACE_CAMPAIGN_FAIL_FINALIZE_RAW_OPEN"},
        {"ACE_CAMPAIGN_FAIL_SUMMARY_WRITE",
         "ACE_CAMPAIGN_FAIL_FINALIZE_SUMMARY_OPEN"},
        {"ACE_CAMPAIGN_FAIL_STATS_WRITE",
         "ACE_CAMPAIGN_FAIL_FINALIZE_STATS_OPEN"},
    };
    for (const auto& item : cases) {
        const fs::path base = makeTempDir("ace-campaign-finalize-failure");
        const fs::path sysfs = base / "sys";
        createRequiredSensors(sysfs);
        const fs::path fake = writeFakeBench(
            base, "output.sh", "echo 'finalize output'\nsleep 0.2\n");
        const fs::path out = base / "results";
        ::setenv(item.trigger, "1", 1);
        ::setenv(item.finalize, "1", 1);
        const auto result = ace::internal::runCampaignCommand(campaignCommand(
            campaignExe, fake.string(), out.string(),
            "--shapes 64 --runs 1 --warmup 1 --iterations 1 --sample-ms 10 --sysfs-root " +
                ace::internal::shellQuote(sysfs.string())) + " 2>&1");
        ::unsetenv(item.trigger);
        ::unsetenv(item.finalize);
        require(result.exitStatus != 0, "finalization failure case must fail campaign");
        std::string finalizeStage =
            std::string(item.finalize).substr(std::string("ACE_CAMPAIGN_FAIL_").size());
        finalizeStage = finalizeStage.substr(
            0, finalizeStage.size() - std::string("_OPEN").size());
        require(result.output.find(
                    "Finalization error: injected " + finalizeStage + " OPEN failure") !=
                    std::string::npos,
                "finalization hook " + finalizeStage + " must be consumed and reported");
        std::error_code sizeError;
        const bool statsEmpty =
            !fs::exists(out / "campaign-stats.csv", sizeError) ||
            fs::file_size(out / "campaign-stats.csv", sizeError) == 0;
        if (finalizeStage == "FINALIZE_STATS") {
            require(statsEmpty,
                    "failed FINALIZE_STATS case must not claim stats evidence");
        } else {
            require(firstLine(readFile(out / "campaign-stats.csv")) ==
                        headerLine(ace::internal::campaignStatsCsvHeader()),
                    "other artifacts must finalize when storage permits");
        }
    }
}

void testCampaignBuildIdentity(const std::string& campaignExe) {
    const auto info = ace::internal::runCampaignCommand(
        ace::internal::shellQuote(campaignExe) + " --build-info");
    require(info.exitStatus == 0, "--build-info must succeed");
    require(info.output.find(std::string("Build type: ") + ace::buildTypeName()) !=
                std::string::npos,
            "--build-info must report the configured build type");
    require(info.output.find(std::string("Commit: ") + ACE_BUILD_COMMIT) !=
                std::string::npos,
            "--build-info must report the build commit");
    const bool release = ace::isBenchmarkReleaseBuild();
    require(info.output.find(std::string("Release build: ") +
                             (release ? "yes" : "no")) != std::string::npos,
            "--build-info must report the Release verdict");

    const fs::path base = makeTempDir("ace-campaign-build-identity");
    const fs::path out = base / "results";
    const auto run = ace::internal::runCampaignCommand(campaignCommand(
        campaignExe, "/bin/false", out.string(), "--shapes 64 --runs 1") + " 2>&1");
    if (!release) {
        require(run.exitStatus == 2 &&
                    run.output.find("requires a Release build") != std::string::npos,
                "a non-Release campaign binary must refuse to run benchmarks");
        require(!fs::exists(out),
                "a refused campaign must not create evidence directories");
    } else {
        require(run.exitStatus != 2,
                "a Release campaign must pass the build gate");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3,
                "usage: ace-benchmark-campaign-test <test-driver> <campaign>");
        testParser();
        testPlan();
        testSummary();
        testNoisyRunValidity();
        testIntegerFileParser();
        testThermalMappingRegressions();
        std::cout << "BUG-08/09 always-run regression checks passed.\n";
        testCampaignBuildIdentity(argv[2]);
        testCallbackExceptionCleanup();
        testWaitSignalAndGroupSetupErrors();
        testParentSignalKillsDescendant(SIGTERM, "SIGTERM");
        testParentSignalKillsDescendant(SIGINT, "SIGINT");
        testParentSignalKillsDescendant(SIGHUP, "SIGHUP");
        if (!ace::isBenchmarkReleaseBuild()) {
            std::cout << "Benchmark campaign end-to-end checks skipped: the "
                         "campaign requires a Release build.\n"
                         "Benchmark campaign build rejection checks passed.\n";
            return 0;
        }
        testCampaignEndToEnd(argv[1]);
        testCampaignNoiseThreshold(argv[1], "exact", 5.0, "OK", "1");
        testCampaignNoiseThreshold(argv[1], "above", 6.0, "HIGH", "0");
        testCampaignRetry(argv[1], false);
        testCampaignRetry(argv[1], true);
        testThermalAbortDuringCooldown(argv[1]);
        testCampaignStopsOnFailure(argv[1]);
        testTelemetryReaderAndThermalAbort(argv[1]);
        testCampaignAppendFailurePreservesPartial(argv[1]);
        testCampaignTelemetryFailurePreservesPartial(argv[1]);
        testEveryIoStage(argv[1]);
        testFinalizationFailures(argv[1]);
        std::cout << "Benchmark campaign checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark campaign checks failed: " << error.what() << '\n';
        return 1;
    }
}
