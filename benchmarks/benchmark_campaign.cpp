#include "ace/benchmark_campaign.hpp"
#include "ace/version.hpp"
#include "ace/build_identity.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ACE_BUILD_COMMIT
#define ACE_BUILD_COMMIT "unknown"
#endif
#ifndef ACE_BUILD_IDENTITY_FILE
#define ACE_BUILD_IDENTITY_FILE ""
#endif
#ifndef ACE_KERNEL_BENCH_EXECUTABLE
#define ACE_KERNEL_BENCH_EXECUTABLE ""
#endif
#ifndef ACE_SHADER_DIR
#define ACE_SHADER_DIR ""
#endif

namespace {

namespace fs = std::filesystem;
using ace::internal::CampaignRunRecord;
using ace::internal::CampaignSummary;

struct Options {
    std::string benchPath;
    std::string outputDirectory = "campaign-results";
    std::string variantA = "matmul-register2x16";
    std::string variantB = "matmul-tiled-16-baseline";
    std::vector<int> shapes{256, 512, 1024};
    int runs = ace::internal::kCampaignDefaultRuns;
    int warmup = ace::internal::kCampaignDefaultWarmup;
    int iterations = ace::internal::kCampaignDefaultIterations;
    int sampleIntervalMilliseconds = 250;
    int maxAttempts = 3;
    int cooldownSeconds = 60;
    int timeoutSeconds = ace::internal::kCampaignDefaultTimeoutSeconds;
    std::string sysfsRoot = "/sys";
};

void printUsage() {
    std::cout
        << "Usage: ace-benchmark-campaign --bench <path-to-ace-kernel-bench> [options]\n"
        << "  --out DIR          raw logs and CSV summaries (default campaign-results)\n"
        << "  --runs N           independent processes per variant (default 5)\n"
        << "  --shapes LIST      comma-separated sizes (default 256,512,1024)\n"
        << "  --warmup N         warmup iterations per process (default 3)\n"
        << "  --iterations N     measured iterations per process (default 20)\n"
        << "  --variant-a NAME   A selector (default matmul-register2x16)\n"
        << "  --variant-b NAME   B selector (default matmul-tiled-16-baseline)\n"
        << "  --sysfs-root DIR   sysfs root (default /sys)\n"
        << "  --sample-ms N      telemetry interval in ms (default 250)\n"
        << "  --timeout-sec N    wall-clock limit per benchmark process attempt (default 300)\n"
        << "  --max-attempts N   total attempts per run (default 3)\n"
        << "  --cooldown-sec N   monitored cooldown before noisy retry (default 60)\n"
        << "  --build-info       print this campaign build identity and exit\n";
}

void printBuildInfo(const ace::internal::BuildIdentity* identity,
                    const std::string& error) {
    std::cout << "Build type: " << ace::buildTypeName() << '\n'
              << "Build mode: " << ace::buildModeName() << '\n'
              << "Commit: " << ACE_BUILD_COMMIT << '\n'
              << "Release build: "
              << (ace::isBenchmarkReleaseBuild() ? "yes" : "no") << '\n'
              << "Identity validation: " << (identity ? "verified" : "FAILED") << '\n';
    if (identity) {
        std::cout << "Source revision: " << identity->sourceRevision << '\n'
                  << "Tracked dirty SHA-256: " << identity->trackedDirtySha256 << '\n'
                  << "Relevant untracked SHA-256: " << identity->untrackedSha256 << '\n'
                  << "Source state SHA-256: " << identity->sourceStateSha256 << '\n'
                  << "Campaign executable SHA-256: "
                  << identity->campaignExecutableSha256 << '\n'
                  << "Kernel benchmark executable SHA-256: "
                  << identity->kernelBenchExecutableSha256 << '\n'
                  << "Identity schema: " << identity->schemaVersion << '\n'
                  << "Manifest SHA-256: " << identity->manifestSha256 << '\n';
    } else if (!error.empty()) {
        std::cout << "Identity error: " << error << '\n';
    }
}

#if !defined(ACE_TEST_IDENTITY_BYPASS) || !ACE_TEST_IDENTITY_BYPASS
ace::internal::BuildIdentity verifyBuildIdentityOrThrow(const char* argv0) {
    ace::internal::BuildIdentity identity =
        ace::internal::readBuildIdentity(ACE_BUILD_IDENTITY_FILE);
    ace::internal::verifyBuildIdentity(
        identity, ACE_BUILD_IDENTITY_FILE,
        ace::internal::currentExecutablePath(argv0), ACE_KERNEL_BENCH_EXECUTABLE,
        ACE_SHADER_DIR);
    return identity;
}
#endif

int parsePositiveInt(const std::string& text, const std::string& option) {
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || value <= 0 || value > 100000) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    return static_cast<int>(value);
}

int parseNonNegativeInt(const std::string& text, const std::string& option) {
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || value < 0 || value > 100000) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    return static_cast<int>(value);
}

std::vector<int> parseShapes(const std::string& text) {
    std::vector<int> shapes;
    std::size_t offset = 0;
    while (offset <= text.size()) {
        const std::size_t comma = text.find(',', offset);
        const std::string item = text.substr(
            offset, comma == std::string::npos ? std::string::npos : comma - offset);
        shapes.push_back(parsePositiveInt(item, "--shapes"));
        if (comma == std::string::npos) break;
        offset = comma + 1;
    }
    if (shapes.empty()) throw std::invalid_argument("--shapes must not be empty");
    return shapes;
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help" || option == "-h") {
            printUsage();
            std::exit(0);
        }
        if (++i >= argc) throw std::invalid_argument("Missing value for " + option);
        const std::string value(argv[i]);
        if (option == "--bench") options.benchPath = value;
        else if (option == "--out") options.outputDirectory = value;
        else if (option == "--runs") options.runs = parsePositiveInt(value, option);
        else if (option == "--warmup") options.warmup = parsePositiveInt(value, option);
        else if (option == "--iterations") options.iterations = parsePositiveInt(value, option);
        else if (option == "--shapes") options.shapes = parseShapes(value);
        else if (option == "--variant-a") options.variantA = value;
        else if (option == "--variant-b") options.variantB = value;
        else if (option == "--sysfs-root") options.sysfsRoot = value;
        else if (option == "--sample-ms") {
            options.sampleIntervalMilliseconds = parsePositiveInt(value, option);
        }
        else if (option == "--timeout-sec") {
            options.timeoutSeconds = parsePositiveInt(value, option);
        }
        else if (option == "--max-attempts") options.maxAttempts = parsePositiveInt(value, option);
        else if (option == "--cooldown-sec") options.cooldownSeconds = parseNonNegativeInt(value, option);
        else throw std::invalid_argument("Unknown option: " + option);
    }
    if (options.benchPath.empty()) {
        throw std::invalid_argument("--bench is required");
    }
    if (options.variantA.empty() || options.variantB.empty()) {
        throw std::invalid_argument("Variant selectors must not be empty");
    }
    if (options.variantA == options.variantB) {
        throw std::invalid_argument("Variant A and B must differ");
    }
    return options;
}

std::string rawLogName(const ace::internal::CampaignRun& run, const int attempt) {
    std::ostringstream name;
    name << run.shape << "-run";
    name << std::setw(2) << std::setfill('0') << (run.runIndex + 1) << '-';
    name << run.variant << "-attempt" << attempt << ".log";
    return name.str();
}

void injectIoFailure(const std::string& stage, const std::string& operation) {
    const std::string variable = "ACE_CAMPAIGN_FAIL_" + stage + "_" + operation;
    if (std::getenv(variable.c_str()) != nullptr)
        throw std::runtime_error("injected " + stage + " " + operation + " failure");
}

std::string stageName(const ace::internal::TelemetrySample& sample) {
    return "TELEMETRY_" + sample.phase;
}

struct CampaignEvidence {
    std::vector<CampaignRunRecord> records;
    std::vector<fs::path> rawPaths;
    std::size_t summaryRowsWritten = 0;
    std::string outputDirectory;
    std::string summaryPath;
    std::string statsPath;
    std::string buildIdentityPath;
    std::string variantA;
    std::string variantB;
    std::vector<int> shapes;
    int runsPerVariant = 0;
    bool initialized = false;
    std::exception_ptr primary;
    std::string finalizationErrors;
};

void writeFile(const fs::path& path, const std::string& text, const std::string& stage) {
    injectIoFailure(stage, "OPEN");
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write " + path.string());
    injectIoFailure(stage, "WRITE");
    out << text;
    injectIoFailure(stage, "FLUSH");
    out.flush();
    if (!out) throw std::runtime_error("Cannot write " + path.string());
    injectIoFailure(stage, "CLOSE");
    out.close();
    if (out.fail()) throw std::runtime_error("Cannot close " + path.string());
}

void appendFile(const fs::path& path, const std::string& text, const std::string& stage) {
    injectIoFailure(stage, "OPEN");
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("Cannot append " + path.string());
    injectIoFailure(stage, "WRITE");
    out << text;
    injectIoFailure(stage, "FLUSH");
    out.flush();
    if (!out) throw std::runtime_error("Cannot append " + path.string());
    injectIoFailure(stage, "CLOSE");
    out.close();
    if (out.fail()) throw std::runtime_error("Cannot close " + path.string());
}

// A partial file may exist after a failed write, so existence alone is not
// evidence. The header must be present and the file must contain bytes.
bool hasCsvHeader(const fs::path& path, const std::string& header) {
    std::ifstream in(path);
    std::string first;
    if (!std::getline(in, first)) return false;
    if (!first.empty() && first.back() == '\r') first.pop_back();
    std::string expected = header;
    if (!expected.empty() && expected.back() == '\n') expected.pop_back();
    return first == expected;
}

bool hasBytes(const fs::path& path) {
    std::error_code error;
    return fs::exists(path, error) && !error &&
           fs::file_size(path, error) > 0 && !error;
}

std::size_t dataRowsInFile(const fs::path& path) {
    std::ifstream in(path);
    std::string line;
    std::size_t rows = 0;
    while (std::getline(in, line)) ++rows;
    return rows == 0 ? 0 : rows - 1;
}

} // namespace

int main(int argc, char** argv) {
    CampaignEvidence evidence;

    ace::internal::BuildIdentity buildIdentity;
    std::string expectedManifestSha256;
    std::string identityError;
    try {
#if !defined(ACE_TEST_IDENTITY_BYPASS) || !ACE_TEST_IDENTITY_BYPASS
        buildIdentity = verifyBuildIdentityOrThrow(argv[0]);
        expectedManifestSha256 = buildIdentity.manifestSha256;
#endif
    } catch (const std::exception& error) {
        identityError = error.what();
    }

    // Informational flags must work even in a non-Release build so an operator
    // can see why a campaign is refused.
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        if (argument == "--build-info") {
            printBuildInfo(identityError.empty() ? &buildIdentity : nullptr,
                           identityError);
            return identityError.empty() ? 0 : 2;
        }
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
    }

    // The campaign itself enforces the Release requirement, not only the
    // ace-dev.sh wrapper.
    if (!ace::isBenchmarkReleaseBuild()) {
        std::cerr << "Campaign requires a Release build with "
                     "ACE_DEVELOPMENT_MODE=OFF; this binary is "
                  << ace::buildTypeName() << " (" << ace::buildModeName()
                  << ").\n";
        return 2;
    }
    if (!ace::internal::isValidCommitString(ACE_BUILD_COMMIT)) {
        std::cerr << "Campaign build commit is not a verifiable Git SHA: "
                  << ACE_BUILD_COMMIT << '\n';
        return 2;
    }
    if (!identityError.empty()) {
        std::cerr << "Campaign build identity verification failed: "
                  << identityError << '\n';
        return 2;
    }

    try {
        if (!ace::internal::installCampaignSignalHandlers()) {
            throw std::runtime_error("Cannot install campaign signal handlers");
        }
        const Options options = parseArgs(argc, argv);
        evidence.outputDirectory = options.outputDirectory;
        evidence.summaryPath = (fs::path(options.outputDirectory) / "campaign-summary.csv").string();
        evidence.statsPath = (fs::path(options.outputDirectory) / "campaign-stats.csv").string();
        evidence.buildIdentityPath =
            (fs::path(options.outputDirectory) / "build-identity.json").string();
        evidence.variantA = options.variantA;
        evidence.variantB = options.variantB;
        evidence.shapes = options.shapes;
        evidence.runsPerVariant = options.runs;

        const fs::path benchPath(options.benchPath);
        if (!fs::exists(benchPath)) {
            std::cerr << "Benchmark executable not found: " << benchPath << '\n';
            return 1;
        }
#if !defined(ACE_TEST_IDENTITY_BYPASS) || !ACE_TEST_IDENTITY_BYPASS
        if (ace::internal::sha256File(benchPath.string()) !=
            buildIdentity.kernelBenchExecutableSha256) {
            throw std::runtime_error("Selected benchmark executable SHA-256 does not match build identity");
        }
        if (std::filesystem::weakly_canonical(benchPath) !=
            std::filesystem::weakly_canonical(ACE_KERNEL_BENCH_EXECUTABLE)) {
            throw std::runtime_error("Selected benchmark executable is not the identity-verified kernel bench");
        }
#endif

        const fs::path outputDirectory(options.outputDirectory);
        const fs::path rawDirectory = outputDirectory / "raw";
        if (std::getenv("ACE_CAMPAIGN_FAIL_MKDIR") != nullptr)
            throw std::runtime_error("injected directory creation failure");
        fs::create_directories(rawDirectory);
#if !defined(ACE_TEST_IDENTITY_BYPASS) || !ACE_TEST_IDENTITY_BYPASS
        fs::copy_file(ACE_BUILD_IDENTITY_FILE, evidence.buildIdentityPath,
                      fs::copy_options::overwrite_existing);
#endif

        const std::vector<ace::internal::CampaignRun> plan =
            ace::internal::planCampaign(options.variantA, options.variantB,
                                        options.shapes, options.runs);

        const fs::path summaryPath = outputDirectory / "campaign-summary.csv";
        const fs::path statsPath = outputDirectory / "campaign-stats.csv";
        const fs::path telemetryPath = outputDirectory / "telemetry.csv";
        writeFile(summaryPath, ace::internal::campaignCsvHeader(), "SUMMARY_HEADER");
        writeFile(telemetryPath, ace::internal::telemetryCsvHeader(), "TELEMETRY_HEADER");
        evidence.initialized = true;

        std::cout << "ACE benchmark campaign: " << plan.size()
                  << " independent processes, serial, interleaved\n"
                  << "Campaign build: " << ace::buildTypeName() << " ("
                  << ace::buildModeName() << "), commit " << ACE_BUILD_COMMIT
                  << '\n'
                  << "Build identity SHA-256: "
                  << (expectedManifestSha256.empty() ? "unavailable" : expectedManifestSha256)
                  << '\n'
                  << "Benchmark: " << benchPath.string() << '\n'
                  << "Raw logs: " << rawDirectory.string() << '\n';

        std::vector<CampaignRunRecord> records;
        evidence.records.reserve(plan.size());
        bool failed = false;
        bool thermalAbort = false;
        std::exception_ptr primaryException;
        ace::internal::TelemetrySample previousRunStart;
        bool havePreviousRunStart = false;

        for (const auto& run : plan) {
            std::cout << '[' << run.order << '/' << plan.size() << "] shape "
                      << run.shape << " " << run.variant << " run "
                      << (run.runIndex + 1) << " ... " << std::flush;
            bool completed = false;
            for (int attempt = 1; attempt <= options.maxAttempts && !completed; ++attempt) {
                CampaignRunRecord record;
                record.run = run;
                record.attempt = attempt;
                ace::internal::MonitoredCommandResult result;
                std::exception_ptr deferredException;
                std::string cleanupError;
                int telemetryFailureSamples = 0;
                auto appendTelemetry = [&](ace::internal::TelemetrySample sample) {
                    sample.executionOrder = run.order;
                    sample.variant = run.variant;
                    sample.shape = run.shape;
                    sample.attempt = attempt;
                    if (sample.phase == "during" && ++telemetryFailureSamples > 1 &&
                        std::getenv("ACE_CAMPAIGN_TEST_FAIL_TELEMETRY") != nullptr)
                        throw std::runtime_error("injected telemetry failure");
                    const std::string telemetryStage = stageName(sample);
                    injectIoFailure(telemetryStage, "OPEN");
                    std::ofstream telemetry(telemetryPath, std::ios::app);
                    if (!telemetry) throw std::runtime_error("Cannot append " + telemetryPath.string());
                    injectIoFailure(telemetryStage, "WRITE");
                    telemetry << ace::internal::telemetryCsvRow(sample);
                    injectIoFailure(telemetryStage, "FLUSH");
                    telemetry.flush();
                    if (!telemetry) throw std::runtime_error("Cannot write " + telemetryPath.string());
                    injectIoFailure(telemetryStage, "CLOSE");
                    telemetry.close();
                    if (telemetry.fail()) throw std::runtime_error("Cannot close " + telemetryPath.string());
                };

                ace::internal::TelemetrySample before;
                try {
                    if (std::getenv("ACE_CAMPAIGN_FAIL_TELEMETRY_READ_BEFORE") != nullptr)
                        throw std::runtime_error("injected before telemetry read failure");
                    before = ace::internal::readTelemetry(
                        options.sysfsRoot, "before", run.order, run.variant,
                        run.shape, attempt);
                    appendTelemetry(before);
                } catch (...) {
                    deferredException = std::current_exception();
                    result.output = "before telemetry failed\n";
                }
                const std::string driftIssue = havePreviousRunStart
                    ? ace::internal::temperatureDriftIssue(previousRunStart, before)
                    : std::string{};
                previousRunStart = before;
                havePreviousRunStart = true;

                if (!driftIssue.empty()) {
                    result.thermalAbort = true;
                    result.abortReason = "unsafe start-temperature drift: " + driftIssue;
                    result.exitStatus = 125;
                    result.output = "SAFETY ABORT before process: " + result.abortReason + "\n";
                } else if (before.thermalAbort) {
                    result.thermalAbort = true;
                    result.abortReason = before.abortReason;
                    result.exitStatus = 125;
                    result.output = "THERMAL ABORT before process: " + before.abortReason + "\n";
                } else if (!deferredException) {
                    try {
                        result = ace::internal::runMonitoredCampaignCommand(
                            ace::internal::buildBenchmarkCommand(
                                benchPath.string(), run, options.warmup, options.iterations),
                            [&](const std::string& phase) {
                                auto sample = ace::internal::readTelemetry(
                                    options.sysfsRoot, phase, run.order, run.variant,
                                    run.shape, attempt);
                                appendTelemetry(sample);
                                return sample;
                            }, options.sampleIntervalMilliseconds,
                            options.timeoutSeconds);
                    } catch (const ace::internal::MonitoredCommandException& error) {
                        result = error.partial();
                        cleanupError = error.cleanupError();
                        try {
                            error.rethrowOriginal();
                        } catch (...) {
                            deferredException = std::current_exception();
                        }
                    }
                }

                ace::internal::TelemetrySample after;
                try {
                    if (std::getenv("ACE_CAMPAIGN_FAIL_TELEMETRY_READ_AFTER") != nullptr)
                        throw std::runtime_error("injected after telemetry read failure");
                    after = ace::internal::readTelemetry(
                        options.sysfsRoot, "after", run.order, run.variant,
                        run.shape, attempt);
                    appendTelemetry(after);
                }
                catch (...) { if (!deferredException) deferredException = std::current_exception(); }
                if (after.thermalAbort && !result.thermalAbort) {
                    result.thermalAbort = true;
                    result.abortReason = after.abortReason;
                    result.exitStatus = 125;
                    result.output += "THERMAL ABORT after process: " + after.abortReason + "\n";
                }

                record.exitStatus = result.exitStatus;
                if (deferredException) record.exitStatus = 1;
                if (!result.cleanupError.empty()) {
                    cleanupError = result.cleanupError;
                    failed = true;
                }
                // A cleanup failure is a separate diagnostic; it must not
                // overwrite the exit status of an abort (timeout 143,
                // interrupt 143, thermal 125).
                if (!cleanupError.empty() && !result.timedOut &&
                    !result.interrupted && !result.thermalAbort)
                    record.exitStatus = 1;
                if (!result.thermalAbort && !result.timedOut &&
                    !result.interrupted) {
                    record.parse = ace::internal::parseBenchmarkOutput(
                        result.output, ACE_BUILD_COMMIT, expectedManifestSha256);
                    record.parsed = record.parse.valid;
                } else {
                    record.parse.error = result.abortReason;
                }
                if (!record.parsed) record.retryReason = record.parse.error;
                else if (!record.parse.cvAvailable) record.retryReason = "CV=N/A";
                else if (record.noisy()) {
                    std::ostringstream reason;
                    reason << "NOISE=HIGH (CV="
                           << std::setprecision(
                                  std::numeric_limits<double>::max_digits10)
                           << record.parse.cvPercent << "%)";
                    record.retryReason = reason.str();
                }

                const bool noisyRun = record.noisy();
                const bool retry = !result.thermalAbort && record.exitStatus == 0 &&
                    record.parsed && record.parse.cvAvailable && record.noisy() &&
                    attempt < options.maxAttempts;
                if (noisyRun && !retry) failed = true;
                record.finalAttempt = !retry;

                if (retry) {
                    std::cout << "NOISE=HIGH CV=" << std::fixed << std::setprecision(2)
                              << record.parse.cvPercent << "%; cooling "
                              << options.cooldownSeconds << " s before attempt "
                              << (attempt + 1) << '\n' << std::flush;
                    for (int slice = 0;
                         slice < options.cooldownSeconds * 20; ++slice) {
                        ::usleep(50000);
                        if (ace::internal::campaignInterrupted()) {
                            result.interrupted = true;
                            result.abortReason = "interrupted during cooldown";
                            record.retryReason = result.abortReason;
                            record.finalAttempt = true;
                            failed = true;
                            break;
                        }
                        if (slice % 20 != 19) continue;
                        ace::internal::TelemetrySample cooling;
                        try {
                            if (std::getenv("ACE_CAMPAIGN_FAIL_TELEMETRY_READ_COOLDOWN") != nullptr)
                                throw std::runtime_error("injected cooldown telemetry read failure");
                            cooling = ace::internal::readTelemetry(
                                options.sysfsRoot, "cooldown", run.order,
                                run.variant, run.shape, attempt);
                            appendTelemetry(cooling);
                        } catch (...) {
                            if (!deferredException) deferredException = std::current_exception();
                            record.retryReason = "cooldown telemetry failure";
                            failed = true;
                            break;
                        }
                        if (cooling.thermalAbort) {
                            result.thermalAbort = true;
                            result.abortReason = "THERMAL ABORT during cooldown: " +
                                                 cooling.abortReason;
                            result.exitStatus = 125;
                            record.exitStatus = 125;
                            thermalAbort = true;
                            failed = true;
                            record.retryReason = result.abortReason;
                            result.output += result.abortReason + "\n";
                            break;
                        }
                    }
                }

                if (result.thermalAbort) {
                    failed = true;
                    thermalAbort = true;
                    record.finalAttempt = true;
                    record.retryReason = result.abortReason;
                } else if (!record.parsed || record.exitStatus != 0) {
                    failed = true;
                } else if (!record.parse.cvAvailable) {
                    failed = true;
                }
                if (!cleanupError.empty()) std::cerr << "Cleanup error: " << cleanupError << '\n';
                if (noisyRun && attempt == options.maxAttempts) {
                    record.retryReason = "retry limit exhausted: " + record.retryReason;
                    std::cout << "Retry limit exhausted; run is NOISE=HIGH and invalid\n";
                }

                if (failed && retry && !result.thermalAbort) {
                    record.finalAttempt = true;
                    record.retryReason = "retry stopped: thermal guard or benchmark failure";
                }
                if (result.interrupted) {
                    record.finalAttempt = true;
                    record.retryReason = result.abortReason;
                }
                const std::string raw = result.output +
                    (record.retryReason.empty() ? std::string{} :
                     "\nATTEMPT STATUS: " + record.retryReason + "\n") +
                    (cleanupError.empty() ? std::string{} :
                     "\nCLEANUP ERROR: " + cleanupError + "\n");
                try { writeFile(rawDirectory / rawLogName(run, attempt), raw, "RAW"); }
                catch (...) { if (!deferredException) deferredException = std::current_exception(); }
                evidence.rawPaths.push_back(rawDirectory / rawLogName(run, attempt));
                records.push_back(record);
                evidence.records.push_back(record);
                try {
                    appendFile(summaryPath, ace::internal::campaignCsvRow(record), "SUMMARY");
                    evidence.summaryRowsWritten = evidence.records.size();
                } catch (...) { if (!deferredException) deferredException = std::current_exception(); }

                if (result.thermalAbort) {
                    const bool unsafeDrift =
                        record.retryReason.rfind("unsafe start-temperature drift:", 0) == 0;
                    std::cout << (unsafeDrift ? "SAFETY ABORT: " : "THERMAL ABORT: ")
                              << record.retryReason << '\n';
                } else if (result.timedOut) {
                    std::cout << "TIMEOUT: " << record.retryReason << '\n';
                } else if (result.interrupted) {
                    std::cout << "INTERRUPTED: " << record.retryReason << '\n';
                } else if (!record.parsed || record.exitStatus != 0) {
                    std::cout << "FAILED (" << record.retryReason << ")\n";
                } else if (!record.noisy()) {
                    std::cout << "ok median=" << std::fixed << std::setprecision(2)
                              << record.parse.medianUs << " us CV="
                              << record.parse.cvPercent << "%\n";
                }

                completed = !retry || failed;
                if (retry && !failed) {
                    std::cout << "Retrying execution order " << run.order
                              << " attempt " << (attempt + 1) << '\n';
                }
                if (!cleanupError.empty()) std::cerr << "Cleanup error: " << cleanupError << '\n';
                if (deferredException) {
                    if (!primaryException) primaryException = deferredException;
                    failed = true;
                    break;
                }
                if (failed) break;
            }
            if (failed) {
                std::cerr << "Campaign stopped at execution order " << run.order
                          << "; partial results kept in " << outputDirectory.string()
                          << '\n';
                break;
            }
        }

        std::string stats = ace::internal::campaignStatsCsvHeader();
        std::cout << "\nSummary of per-process medians:\n";
        for (const int shape : options.shapes) {
            for (const std::string* variant :
                 {&options.variantA, &options.variantB}) {
                const CampaignSummary summary =
                    ace::internal::summarizeVariantShape(records, *variant, shape,
                                                         options.runs);
                stats += ace::internal::campaignStatsCsvRow(summary, *variant, shape);
                std::cout << "  " << shape << " " << *variant << ": runs "
                          << summary.runsValid << '/' << summary.runsTotal
                          << " median=" << std::fixed << std::setprecision(2)
                          << summary.medianUs << " us iqr=" << summary.iqrUs
                          << " us cv=";
                if (summary.cvAvailable) {
                    std::cout << summary.cvPercent << '%';
                } else {
                    std::cout << "N/A";
                }
                std::cout << (summary.valid ? "" : " INVALID") << '\n';
            }
        }
        std::exception_ptr statsException;
        try { writeFile(statsPath, stats, "STATS"); }
        catch (...) { statsException = std::current_exception(); }
        std::cout << "Summary: " << summaryPath.string() << '\n'
                  << "Stats:   " << statsPath.string() << '\n'
                  << "Telemetry: " << telemetryPath.string() << '\n';

        if (primaryException) std::rethrow_exception(primaryException);
        if (statsException) std::rethrow_exception(statsException);
        return failed || thermalAbort ? 1 : 0;
    } catch (const ace::internal::MonitoredCommandException& error) {
        evidence.primary = std::current_exception();
        std::cerr << "Campaign error: " << error.what() << '\n';
        if (!error.cleanupError().empty())
            std::cerr << "Cleanup error: " << error.cleanupError() << '\n';
        try {
            error.rethrowOriginal();
        } catch (const std::exception& original) {
            std::cerr << "Original error: " << original.what() << '\n';
        } catch (...) {
            std::cerr << "Original error: non-standard exception\n";
        }
    } catch (const std::exception& error) {
        evidence.primary = std::current_exception();
        std::cerr << "Campaign error: " << error.what() << '\n';
    }
    if (!evidence.outputDirectory.empty()) {
        const fs::path output(evidence.outputDirectory);
        const fs::path rawDirectory = output / "raw";
        const fs::path telemetryPath = output / "telemetry.csv";
        const std::string summaryHeader = ace::internal::campaignCsvHeader();
        const std::string telemetryHeader = ace::internal::telemetryCsvHeader();
        const std::string statsHeader = ace::internal::campaignStatsCsvHeader();
        const bool hadStatsBeforeFinalization =
            hasCsvHeader(evidence.statsPath, statsHeader);
        auto attemptFinalization = [&](auto&& action) {
            try {
                action();
            } catch (const std::exception& error) {
                if (!evidence.finalizationErrors.empty())
                    evidence.finalizationErrors += "; ";
                evidence.finalizationErrors += error.what();
            }
        };
        attemptFinalization([&] {
            if (std::getenv("ACE_CAMPAIGN_FAIL_MKDIR") != nullptr)
                throw std::runtime_error("injected directory creation failure");
            fs::create_directories(rawDirectory);
        });
        for (const auto& record : evidence.records) {
            const fs::path rawPath = rawDirectory / rawLogName(record.run, record.attempt);
            if (hasBytes(rawPath)) continue;
            attemptFinalization([&] {
                writeFile(rawPath, "Partial run record; raw output unavailable\n", "FINALIZE_RAW");
            });
        }
        if (!evidence.initialized && !hasCsvHeader(evidence.summaryPath, summaryHeader))
            attemptFinalization([&] {
                writeFile(evidence.summaryPath, summaryHeader, "FINALIZE_SUMMARY_HEADER");
            });
        if (!evidence.initialized && !hasCsvHeader(telemetryPath, telemetryHeader))
            attemptFinalization([&] {
                writeFile(telemetryPath, telemetryHeader, "FINALIZE_TELEMETRY_HEADER");
            });
        for (std::size_t i = std::max(
                 evidence.summaryRowsWritten,
                 hasCsvHeader(evidence.summaryPath, summaryHeader)
                     ? dataRowsInFile(evidence.summaryPath) : 0U);
             i < evidence.records.size(); ++i)
            attemptFinalization([&] {
                appendFile(evidence.summaryPath,
                           ace::internal::campaignCsvRow(evidence.records[i]),
                           "FINALIZE_SUMMARY");
            });
        if (!hadStatsBeforeFinalization)
            attemptFinalization([&] {
                std::string stats = statsHeader;
                for (const int shape : evidence.shapes) {
                    for (const std::string* variant :
                         {&evidence.variantA, &evidence.variantB}) {
                        stats += ace::internal::campaignStatsCsvRow(
                            ace::internal::summarizeVariantShape(
                                evidence.records, *variant, shape,
                                evidence.runsPerVariant),
                            *variant, shape);
                    }
                }
                writeFile(evidence.statsPath, stats, "FINALIZE_STATS");
            });
    }
    if (!evidence.finalizationErrors.empty())
        std::cerr << "Finalization error: " << evidence.finalizationErrors << '\n';
    return evidence.primary ? 1 : 0;
}
