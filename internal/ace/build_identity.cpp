#include "ace/build_identity.hpp"

#include <openssl/evp.h>

#include <array>
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace ace::internal {
namespace {

struct JsonValue {
    char kind = 0;
    std::string scalar;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : text_(text) {}

    JsonValue parse() {
        JsonValue value = parseValue();
        whitespace();
        if (offset_ != text_.size()) fail("trailing JSON data");
        return value;
    }

private:
    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error(std::string("Invalid build identity JSON: ") + message);
    }

    void whitespace() {
        while (offset_ < text_.size() &&
               (text_[offset_] == ' ' || text_[offset_] == '\n' ||
                text_[offset_] == '\r' || text_[offset_] == '\t')) ++offset_;
    }

    bool consume(const char character) {
        whitespace();
        if (offset_ < text_.size() && text_[offset_] == character) {
            ++offset_;
            return true;
        }
        return false;
    }

    std::string parseString() {
        if (!consume('"')) fail("expected string");
        std::string result;
        while (offset_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[offset_++]);
            if (c == '"') return result;
            if (c < 0x20U) fail("control byte in string");
            if (c != '\\') {
                result.push_back(static_cast<char>(c));
                continue;
            }
            if (offset_ >= text_.size()) fail("unfinished escape");
            const char escaped = text_[offset_++];
            switch (escaped) {
                case '"': result.push_back('"'); break;
                case '\\': result.push_back('\\'); break;
                case '/': result.push_back('/'); break;
                case 'b': result.push_back('\b'); break;
                case 'f': result.push_back('\f'); break;
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                default: fail("unsupported escape (identity paths are hex encoded)");
            }
        }
        fail("unterminated string");
    }

    JsonValue parseValue() {
        whitespace();
        if (offset_ >= text_.size()) fail("unexpected end");
        if (text_[offset_] == '{') {
            ++offset_;
            JsonValue value;
            value.kind = 'o';
            if (consume('}')) return value;
            do {
                const std::string key = parseString();
                if (!consume(':')) fail("expected colon");
                if (!value.object.emplace(key, parseValue()).second)
                    fail("duplicate object key");
            } while (consume(','));
            if (!consume('}')) fail("expected object close");
            return value;
        }
        if (text_[offset_] == '[') {
            ++offset_;
            JsonValue value;
            value.kind = 'a';
            if (consume(']')) return value;
            do value.array.push_back(parseValue()); while (consume(','));
            if (!consume(']')) fail("expected array close");
            return value;
        }
        if (text_[offset_] == '"') {
            JsonValue value;
            value.kind = 's';
            value.scalar = parseString();
            return value;
        }
        const std::size_t begin = offset_;
        while (offset_ < text_.size() &&
               (std::isdigit(static_cast<unsigned char>(text_[offset_])) != 0 ||
                text_[offset_] == '-')) ++offset_;
        if (begin == offset_) fail("unsupported value");
        JsonValue value;
        value.kind = 'n';
        value.scalar = text_.substr(begin, offset_ - begin);
        return value;
    }

    const std::string& text_;
    std::size_t offset_ = 0;
};

const JsonValue& field(const JsonValue& object, const char* name,
                       const char kind) {
    const auto found = object.object.find(name);
    if (object.kind != 'o' || found == object.object.end() ||
        found->second.kind != kind) {
        throw std::runtime_error(std::string("Missing/invalid build identity field: ") + name);
    }
    return found->second;
}

std::string hex(const std::string& input) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string output;
    output.reserve(input.size() * 2U);
    for (const unsigned char byte : input) {
        output.push_back(digits[byte >> 4U]);
        output.push_back(digits[byte & 0x0fU]);
    }
    return output;
}

std::string unhex(const std::string& input) {
    if ((input.size() % 2U) != 0U) throw std::runtime_error("Odd-length identity record hex");
    const auto digit = [](const char c) -> unsigned int {
        if (c >= '0' && c <= '9') return static_cast<unsigned int>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<unsigned int>(c - 'a' + 10);
        throw std::runtime_error("Identity records must use lowercase hex");
    };
    std::string output;
    output.reserve(input.size() / 2U);
    for (std::size_t i = 0; i < input.size(); i += 2U)
        output.push_back(static_cast<char>((digit(input[i]) << 4U) | digit(input[i + 1U])));
    return output;
}

std::string sha256Bytes(const std::string& input) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    EVP_MD_CTX* context = EVP_MD_CTX_new();
    if (context == nullptr) throw std::runtime_error("EVP_MD_CTX_new failed");
    const bool ok = EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1 &&
                    EVP_DigestUpdate(context, input.data(), input.size()) == 1 &&
                    EVP_DigestFinal_ex(context, digest.data(), &length) == 1;
    EVP_MD_CTX_free(context);
    if (!ok || length != 32U) throw std::runtime_error("OpenSSL EVP SHA-256 failed");
    static constexpr char digits[] = "0123456789abcdef";
    std::string output;
    output.reserve(length * 2U);
    for (unsigned int i = 0; i < length; ++i) {
        output.push_back(digits[digest[i] >> 4U]);
        output.push_back(digits[digest[i] & 0x0fU]);
    }
    return output;
}

void requireSha(const std::string& value, const char* fieldName) {
    if (value.size() != 64U ||
        !std::all_of(value.begin(), value.end(), [](const unsigned char c) {
            return std::isxdigit(c) != 0;
        })) {
        throw std::runtime_error(std::string("Invalid SHA-256 in manifest: ") + fieldName);
    }
}

} // namespace

std::string sha256File(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open artifact for SHA-256: " + path);
    EVP_MD_CTX* context = EVP_MD_CTX_new();
    if (context == nullptr) throw std::runtime_error("EVP_MD_CTX_new failed");
    bool ok = EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1;
    std::array<char, 64U * 1024U> buffer{};
    while (ok && input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = input.gcount();
        if (count > 0) ok = EVP_DigestUpdate(context, buffer.data(),
                                             static_cast<std::size_t>(count)) == 1;
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    ok = ok && input.eof() && EVP_DigestFinal_ex(context, digest.data(), &length) == 1;
    EVP_MD_CTX_free(context);
    if (!ok || length != 32U) throw std::runtime_error("OpenSSL EVP SHA-256 failed for " + path);
    static constexpr char digits[] = "0123456789abcdef";
    std::string output;
    output.reserve(length * 2U);
    for (unsigned int i = 0; i < length; ++i) {
        output.push_back(digits[digest[i] >> 4U]);
        output.push_back(digits[digest[i] & 0x0fU]);
    }
    return output;
}

std::string sha256Text(const std::string& text) {
    return sha256Bytes(text);
}

std::string sha256Hex(const std::string& bytes) {
    return hex(bytes);
}

std::string unhexBytes(const std::string& encoded) {
    return unhex(encoded);
}

std::string canonicalBuildIdentityPayload(const BuildIdentity& identity) {
    std::string payload = "{\"schema_version\":" + std::to_string(identity.schemaVersion) +
        ",\"source_revision\":\"" + identity.sourceRevision +
        "\",\"tracked_dirty_sha256\":\"" + identity.trackedDirtySha256 +
        "\",\"tracked_records_hex\":\"" + identity.trackedRecordsHex +
        "\",\"relevant_untracked_sha256\":\"" + identity.untrackedSha256 +
        "\",\"untracked_records_hex\":\"" + identity.untrackedRecordsHex +
        "\",\"source_state_sha256\":\"" + identity.sourceStateSha256 +
        "\",\"campaign_executable_sha256\":\"" + identity.campaignExecutableSha256 +
        "\",\"kernel_bench_executable_sha256\":\"" + identity.kernelBenchExecutableSha256 +
        "\",\"shaders\":[";
    for (std::size_t i = 0; i < identity.shaders.size(); ++i) {
        if (i != 0U) payload += ',';
        payload += "{\"name\":\"" + identity.shaders[i].name +
                   "\",\"sha256\":\"" + identity.shaders[i].sha256 + "\"}";
    }
    payload += "]}";
    return payload;
}

BuildIdentity readBuildIdentity(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open build identity manifest: " + path);
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    const JsonValue root = JsonParser(text).parse();
    BuildIdentity identity;
    const auto& schema = field(root, "schema_version", 'n').scalar;
    if (schema != "1") throw std::runtime_error("Unsupported build identity schema: " + schema);
    identity.schemaVersion = 1;
    identity.sourceRevision = field(root, "source_revision", 's').scalar;
    identity.trackedDirtySha256 = field(root, "tracked_dirty_sha256", 's').scalar;
    identity.trackedRecordsHex = field(root, "tracked_records_hex", 's').scalar;
    identity.untrackedSha256 = field(root, "relevant_untracked_sha256", 's').scalar;
    identity.untrackedRecordsHex = field(root, "untracked_records_hex", 's').scalar;
    identity.sourceStateSha256 = field(root, "source_state_sha256", 's').scalar;
    identity.campaignExecutableSha256 = field(root, "campaign_executable_sha256", 's').scalar;
    identity.kernelBenchExecutableSha256 = field(root, "kernel_bench_executable_sha256", 's').scalar;
    identity.manifestSha256 = field(root, "manifest_sha256", 's').scalar;
    const auto& shaders = field(root, "shaders", 'a').array;
    for (const auto& item : shaders) {
        identity.shaders.push_back({field(item, "name", 's').scalar,
                                    field(item, "sha256", 's').scalar});
    }
    if (root.object.size() != 11U) throw std::runtime_error("Unexpected build identity fields");
    if (identity.sourceRevision.size() != 40U ||
        !std::all_of(identity.sourceRevision.begin(), identity.sourceRevision.end(),
                     [](const unsigned char c) { return std::isxdigit(c) != 0; }))
        throw std::runtime_error("Invalid full source revision in build identity");
    requireSha(identity.trackedDirtySha256, "tracked_dirty_sha256");
    requireSha(identity.untrackedSha256, "relevant_untracked_sha256");
    requireSha(identity.sourceStateSha256, "source_state_sha256");
    requireSha(identity.campaignExecutableSha256, "campaign_executable_sha256");
    requireSha(identity.kernelBenchExecutableSha256, "kernel_bench_executable_sha256");
    requireSha(identity.manifestSha256, "manifest_sha256");
    for (const auto& shader : identity.shaders) requireSha(shader.sha256, "shader sha256");
    const std::string trackedRecords = unhex(identity.trackedRecordsHex);
    const std::string untrackedRecords = unhex(identity.untrackedRecordsHex);
    if (sha256Bytes(trackedRecords) != identity.trackedDirtySha256 ||
        sha256Bytes(untrackedRecords) != identity.untrackedSha256)
        throw std::runtime_error("Build identity source-record digest mismatch");
    const std::string sourceState = identity.sourceRevision + "\n" +
        identity.trackedDirtySha256 + "\n" + identity.untrackedSha256 + "\n" +
        trackedRecords + "--UNTRACKED--\n" + untrackedRecords;
    if (sha256Bytes(sourceState) != identity.sourceStateSha256)
        throw std::runtime_error("Build identity source-state digest mismatch");
    if (sha256Bytes(canonicalBuildIdentityPayload(identity)) != identity.manifestSha256)
        throw std::runtime_error("Build identity manifest digest mismatch");
    return identity;
}

void verifyBuildIdentity(const BuildIdentity& identity,
                         const std::string& manifestPath,
                         const std::string& campaignExecutable,
                         const std::string& kernelBenchExecutable,
                         const std::string& shaderDirectory) {
    const BuildIdentity reread = readBuildIdentity(manifestPath);
    if (reread.manifestSha256 != identity.manifestSha256)
        throw std::runtime_error("Build identity manifest changed while reading");
    if (sha256File(campaignExecutable) != identity.campaignExecutableSha256)
        throw std::runtime_error("Campaign executable SHA-256 mismatch");
    if (sha256File(kernelBenchExecutable) != identity.kernelBenchExecutableSha256)
        throw std::runtime_error("Kernel benchmark executable SHA-256 mismatch");
    for (const auto& shader : identity.shaders) {
        const std::string path = (std::filesystem::path(shaderDirectory) / shader.name).string();
        if (sha256File(path) != shader.sha256)
            throw std::runtime_error("SPIR-V SHA-256 mismatch: " + shader.name);
    }
}

std::string currentExecutablePath(const char* argv0) {
    std::array<char, 4096> buffer{};
    const ssize_t length = ::readlink("/proc/self/exe", buffer.data(), buffer.size() - 1U);
    if (length > 0) return std::string(buffer.data(), static_cast<std::size_t>(length));
    std::error_code error;
    const auto path = std::filesystem::canonical(argv0, error);
    if (error) throw std::runtime_error("Cannot resolve current executable path");
    return path.string();
}

} // namespace ace::internal
