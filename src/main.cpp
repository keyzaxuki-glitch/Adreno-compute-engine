#include "ace/version.hpp"
#include "ace/vulkan_context.hpp"
#include "ace/error.hpp"

#include <cctype>
#include <exception>
#include <iostream>
#include <string>

namespace {

void printUsage(const char* executable) {
    std::cout
        << "Usage: " << executable << " [option]\n\n"
        << "Options:\n"
        << "  --require-adreno-618  Fail unless the selected device is Adreno 618\n"
        << "  --validation          Enable VK_LAYER_KHRONOS_validation when available\n"
        << "  --require-validation  Fail unless the validation layer is available\n"
        << "  --help                Show this help\n\n"
        << "The utility creates a headless Vulkan instance, selects a hardware\n"
        << "GPU with a compute queue, creates a logical device, and prints\n"
        << "device capabilities. CPU/software Vulkan devices are excluded.\n";
}

bool containsAdreno618(const std::string& deviceName) {
    // Ignore spaces and punctuation: Turnip reports
    // "Turnip Adreno (TM) 618", not simply "Adreno 618".
    std::string normalized;

    for (const unsigned char character : deviceName) {
        if (std::isalnum(character)) {
            normalized += static_cast<char>(
                std::tolower(character)
            );
        }
    }

    return normalized.find("adreno618") != std::string::npos ||
           normalized.find("adrenotm618") != std::string::npos;
}

} // namespace

int main(int argc, char* argv[]) {
    bool requireAdreno618 = false;
    ace::VulkanContextOptions contextOptions{};

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        if (argument == "--require-adreno-618") {
            requireAdreno618 = true;
            continue;
        }
        if (argument == "--validation") {
            contextOptions.enableValidation = true;
            continue;
        }
        if (argument == "--require-validation") {
            contextOptions.enableValidation = true;
            contextOptions.requireValidation = true;
            continue;
        }

        std::cerr << "Unknown option: " << argument << "\n";
        printUsage(argv[0]);
        return 2;
    }

    try {
        ace::VulkanContext context(contextOptions);
        ace::printDeviceReport(std::cout, context);

        const std::string selectedDevice =
            context.deviceInfo().properties.deviceName;

        if (requireAdreno618 && !containsAdreno618(selectedDevice)) {
            std::cerr
                << "\nERROR: --require-adreno-618 was specified, but the "
                << "selected device is '" << selectedDevice << "'.\n";
            return 3;
        }

        if (!containsAdreno618(selectedDevice)) {
            std::cerr
                << "\nNOTICE: Adreno 618 was not selected. The reported "
                << "hardware GPU is being used; no CPU/software fallback "
                << "was selected.\n";
        }

        std::cout << "\nACE Vulkan bootstrap completed successfully.\n";
        return 0;
    } catch (const ace::VulkanError& error) {
        std::cerr << "ACE Vulkan failure in " << error.operation()
                  << ": " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "ACE initialization failed: " << error.what() << '\n';
        return 1;
    }
}
