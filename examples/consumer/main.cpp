#include <ace/engine.hpp>

#include <exception>
#include <iomanip>
#include <iostream>

int main() {
    try {
        ace::Engine engine;
        const ace::DeviceSummary device = engine.deviceSummary();
        const ace::EngineOptions options;
        std::cout << "External ACE consumer\n"
                  << "Build mode: "
                  << (ACE_DEVELOPMENT_MODE ? "Development" : "Production") << '\n'
                  << "Validation requested by default: "
                  << (options.enableValidation ? "yes" : "no") << '\n'
                  << "Device: " << device.name << '\n'
                  << "Vendor ID: 0x" << std::hex << device.vendorId << '\n'
                  << "Device ID: 0x" << device.deviceId << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACE consumer failed: " << error.what() << '\n';
        return 1;
    }
}
