#include "ace/build_identity.hpp"
#include "ace/benchmark_campaign.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::string tempDirectory() {
    const auto base = std::filesystem::temp_directory_path() /
        ("ace-build-identity-" + std::to_string(
            static_cast<unsigned long long>(std::filesystem::file_time_type::clock::now()
                .time_since_epoch().count())));
    std::filesystem::create_directories(base);
    return base.string();
}

void write(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    if (!out) throw std::runtime_error("failed to write test artifact");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 6 && std::string(argv[1]) == "--manifest") {
            const auto generated = ace::internal::readBuildIdentity(argv[2]);
            ace::internal::verifyBuildIdentity(generated, argv[2], argv[3], argv[4], argv[5]);
            std::cout << "Generated build identity manifest verified for "
                      << generated.sourceRevision << ".\n";
            return 0;
        }
        require(argc == 1, "usage: ace-build-identity-test [--manifest FILE CAMPAIGN BENCH SHADERS]");
        const std::filesystem::path root(tempDirectory());
        const auto executable = root / "campaign";
        const auto bench = root / "kernel-bench";
        const auto shaderDir = root / "shaders";
        const auto manifest = root / "identity.json";
        std::filesystem::create_directories(shaderDir);
        write(executable, "campaign bytes");
        write(bench, "bench bytes");
        write(shaderDir / "matmul.spv", "spirv bytes");

        ace::internal::BuildIdentity identity;
        identity.schemaVersion = 1;
        identity.sourceRevision = std::string(40, 'a');
        const std::string trackedRecords = "src| M|" + ace::internal::sha256Text("tracked") + "\n";
        const std::string untrackedRecords = "internal/new.cpp|" +
            ace::internal::sha256Text("untracked") + "\n";
        identity.trackedDirtySha256 = ace::internal::sha256Text(trackedRecords);
        identity.trackedRecordsHex = ace::internal::sha256Hex(trackedRecords);
        identity.untrackedSha256 = ace::internal::sha256Text(untrackedRecords);
        identity.untrackedRecordsHex = ace::internal::sha256Hex(untrackedRecords);
        identity.sourceStateSha256 = ace::internal::sha256Text(
            identity.sourceRevision + "\n" + identity.trackedDirtySha256 + "\n" +
            identity.untrackedSha256 + "\n" + trackedRecords +
            "--UNTRACKED--\n" + untrackedRecords);
        identity.campaignExecutableSha256 = ace::internal::sha256File(executable.string());
        identity.kernelBenchExecutableSha256 = ace::internal::sha256File(bench.string());
        identity.shaders.push_back({"matmul.spv", ace::internal::sha256File(
            (shaderDir / "matmul.spv").string())});
        identity.manifestSha256 = ace::internal::sha256Text(
            ace::internal::canonicalBuildIdentityPayload(identity));
        const std::string payload = ace::internal::canonicalBuildIdentityPayload(identity);
        const std::string full = payload.substr(0, payload.size() - 1) +
            ",\"manifest_sha256\":\"" + identity.manifestSha256 + "\"}";
        write(manifest, full);

        const auto parsed = ace::internal::readBuildIdentity(manifest.string());
        ace::internal::verifyBuildIdentity(parsed, manifest.string(), executable.string(),
                                           bench.string(), shaderDir.string());

        write(bench, "tampered benchmark bytes");
        bool artifactRejected = false;
        try {
            ace::internal::verifyBuildIdentity(parsed, manifest.string(), executable.string(),
                                               bench.string(), shaderDir.string());
        } catch (const std::exception&) { artifactRejected = true; }
        require(artifactRejected, "tampered executable must be rejected");

        write(bench, "bench bytes");
        write(shaderDir / "matmul.spv", "tampered spirv");
        bool shaderRejected = false;
        try {
            ace::internal::verifyBuildIdentity(parsed, manifest.string(), executable.string(),
                                               bench.string(), shaderDir.string());
        } catch (const std::exception&) { shaderRejected = true; }
        require(shaderRejected, "tampered SPIR-V must be rejected");

        write(shaderDir / "matmul.spv", "spirv bytes");
        write(executable, "tampered campaign bytes");
        bool campaignRejected = false;
        try {
            ace::internal::verifyBuildIdentity(parsed, manifest.string(), executable.string(),
                                               bench.string(), shaderDir.string());
        } catch (const std::exception&) { campaignRejected = true; }
        require(campaignRejected, "tampered campaign executable must be rejected");
        write(executable, "campaign bytes");

        std::string inconsistent = full;
        const std::size_t revision = inconsistent.find(identity.sourceRevision);
        require(revision != std::string::npos, "test manifest must carry the source revision");
        inconsistent.replace(revision, identity.sourceRevision.size(), std::string(40, 'b'));
        write(manifest, inconsistent);
        bool inconsistentRejected = false;
        try { (void)ace::internal::readBuildIdentity(manifest.string()); }
        catch (const std::exception&) { inconsistentRejected = true; }
        require(inconsistentRejected, "manifest with a mismatched digest must be rejected");

        bool missingRejected = false;
        try { (void)ace::internal::readBuildIdentity((root / "absent.json").string()); }
        catch (const std::exception&) { missingRejected = true; }
        require(missingRejected, "missing manifest must be rejected");

        write(manifest, "{}");
        bool malformedRejected = false;
        try { (void)ace::internal::readBuildIdentity(manifest.string()); }
        catch (const std::exception&) { malformedRejected = true; }
        require(malformedRejected, "malformed manifest must be rejected");

        const std::string parsedRecords = ace::internal::unhexBytes(identity.trackedRecordsHex);
        require(parsedRecords.find("src| M|") == 0,
                "tracked dirty record must round-trip through hex encoding");
        const auto csv = ace::internal::parseBenchmarkOutput(
            "Build mode: Production\nBuild type: Release\nCommit: abcdef0\n"
            "Source revision: " + identity.sourceRevision + "\n"
            "Source state SHA-256: " + identity.sourceStateSha256 + "\n"
            "Manifest SHA-256: " + identity.manifestSha256 + "\n"
            "Kernel benchmark executable SHA-256: " + identity.kernelBenchExecutableSha256 + "\n"
            "Shader SPIR-V SHA-256: " + identity.shaders[0].sha256 + "\n"
            "Device: Turnip Adreno (TM) 618\nVendor ID: 0x5143\n"
            "Device ID: 0x06010800\nDevice type: Integrated GPU\n"
            "GPU command interval [us] median=10 cv=1.00% cv_full=1% iqr=0\n",
            "abcdef0", identity.manifestSha256);
        require(csv.valid && csv.manifestSha256 == identity.manifestSha256 &&
                    csv.shaderSpirvSha256 == identity.shaders[0].sha256,
                "benchmark provenance fields must parse and match manifest identity");

        require(ace::internal::campaignCsvHeader().find("build_identity_sha256") !=
                    std::string::npos,
                "campaign CSV must carry the build identity digest");
        std::filesystem::remove_all(root);
        std::cout << "Build identity checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Build identity checks failed: " << error.what() << '\n';
        return 1;
    }
}
