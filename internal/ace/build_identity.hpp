#pragma once

#include <string>
#include <cstdint>
#include <vector>

namespace ace::internal {

struct ShaderIdentity {
    std::string name;
    std::string sha256;
};

struct BuildIdentity {
    int schemaVersion = 0;
    std::string sourceRevision;
    std::string trackedDirtySha256;
    std::string trackedRecordsHex;
    std::string untrackedSha256;
    std::string untrackedRecordsHex;
    std::string sourceStateSha256;
    std::string campaignExecutableSha256;
    std::string kernelBenchExecutableSha256;
    std::vector<ShaderIdentity> shaders;
    std::string manifestSha256;
};

std::string sha256File(const std::string& path);
std::string sha256Text(const std::string& text);
std::string sha256Hex(const std::string& bytes);
std::string unhexBytes(const std::string& hex);
BuildIdentity readBuildIdentity(const std::string& path);
std::string canonicalBuildIdentityPayload(const BuildIdentity& identity);
void verifyBuildIdentity(const BuildIdentity& identity,
                        const std::string& manifestPath,
                        const std::string& campaignExecutable,
                        const std::string& kernelBenchExecutable,
                        const std::string& shaderDirectory);
std::string currentExecutablePath(const char* argv0);

} // namespace ace::internal
