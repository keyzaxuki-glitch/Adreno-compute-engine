#include "ace/vulkan_context.hpp"
#include "ace/version.hpp"
#include "ace/error.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ace {
namespace {

bool isAtLeastVulkan11(const std::uint32_t version) {
    const auto major = VK_VERSION_MAJOR(version);
    const auto minor = VK_VERSION_MINOR(version);
    return major > 1U || (major == 1U && minor >= 1U);
}

bool isAtLeastVulkan12(const std::uint32_t version) {
    const auto major = VK_VERSION_MAJOR(version);
    const auto minor = VK_VERSION_MINOR(version);
    return major > 1U || (major == 1U && minor >= 2U);
}

std::string lowercase(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](const unsigned char character) {
            return static_cast<char>(std::tolower(character));
        }
    );
    return value;
}

std::vector<VkLayerProperties> instanceLayers() {
    std::uint32_t count = 0;
    checkVk(
        vkEnumerateInstanceLayerProperties(&count, nullptr),
        "vkEnumerateInstanceLayerProperties(count)"
    );

    std::vector<VkLayerProperties> layers(count);
    if (count > 0U) {
        checkVk(
            vkEnumerateInstanceLayerProperties(&count, layers.data()),
            "vkEnumerateInstanceLayerProperties(list)"
        );
        layers.resize(count);
    }
    return layers;
}

std::vector<VkExtensionProperties> instanceExtensions() {
    std::uint32_t count = 0;
    checkVk(
        vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr),
        "vkEnumerateInstanceExtensionProperties(count)"
    );

    std::vector<VkExtensionProperties> extensions(count);
    if (count > 0U) {
        checkVk(
            vkEnumerateInstanceExtensionProperties(
                nullptr, &count, extensions.data()
            ),
            "vkEnumerateInstanceExtensionProperties(list)"
        );
        extensions.resize(count);
    }
    return extensions;
}

bool hasLayer(
    const std::vector<VkLayerProperties>& layers,
    const char* layerName
) {
    return std::any_of(
        layers.begin(),
        layers.end(),
        [layerName](const VkLayerProperties& layer) {
            return std::string(layer.layerName) == layerName;
        }
    );
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugMessageCallback(
    const VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    const VkDebugUtilsMessageTypeFlagsEXT messageTypes,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData
) {
    (void)messageTypes;
    (void)userData;

    const char* label = "INFO";
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0U) {
        label = "ERROR";
    } else if (
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0U
    ) {
        label = "WARNING";
    }

    std::cerr << "[Vulkan " << label << "] "
              << (callbackData != nullptr && callbackData->pMessage != nullptr
                      ? callbackData->pMessage
                      : "Debug callback received an empty message.")
              << '\n';
    return VK_FALSE;
}

bool isKnownSoftwareDeviceName(const std::string& name) {
    const auto value = lowercase(name);
    return value.find("llvmpipe") != std::string::npos ||
           value.find("lavapipe") != std::string::npos ||
           value.find("swiftshader") != std::string::npos ||
           value.find("software rasterizer") != std::string::npos;
}

bool isHardwareGpuType(const VkPhysicalDeviceType type) {
    return type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
           type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
           type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
}

std::vector<VkExtensionProperties> deviceExtensions(
    const VkPhysicalDevice physicalDevice
) {
    std::uint32_t count = 0;
    checkVk(
        vkEnumerateDeviceExtensionProperties(
            physicalDevice, nullptr, &count, nullptr
        ),
        "vkEnumerateDeviceExtensionProperties(count)"
    );

    std::vector<VkExtensionProperties> extensions(count);
    if (count > 0U) {
        checkVk(
            vkEnumerateDeviceExtensionProperties(
                physicalDevice, nullptr, &count, extensions.data()
            ),
            "vkEnumerateDeviceExtensionProperties(list)"
        );
        extensions.resize(count);
    }
    return extensions;
}

bool hasExtension(
    const std::vector<VkExtensionProperties>& extensions,
    const char* extensionName
) {
    return std::any_of(
        extensions.begin(),
        extensions.end(),
        [extensionName](const VkExtensionProperties& extension) {
            return std::string(extension.extensionName) == extensionName;
        }
    );
}

bool supportsDriverProperties(
    const VkPhysicalDevice physicalDevice,
    const std::uint32_t apiVersion
) {
    if (isAtLeastVulkan12(apiVersion)) {
        return true;
    }

#if defined(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)
    const auto extensions = deviceExtensions(physicalDevice);
    return hasExtension(
        extensions, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME
    );
#else
    (void)physicalDevice;
    return false;
#endif
}

bool findComputeQueue(
    const VkPhysicalDevice physicalDevice,
    ComputeQueueInfo& selectedQueue
) {
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        physicalDevice, &count, nullptr
    );

    if (count == 0U) {
        return false;
    }

    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(
        physicalDevice, &count, families.data()
    );

    int bestScore = -1;
    for (std::uint32_t index = 0; index < count; ++index) {
        const auto& family = families[index];
        if (family.queueCount == 0U ||
            (family.queueFlags & VK_QUEUE_COMPUTE_BIT) == 0U) {
            continue;
        }

        // Prefer a compute-only family when the driver exposes one.
        const bool graphics =
            (family.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0U;
        const int score = graphics ? 0 : 10;

        if (score > bestScore) {
            bestScore = score;
            selectedQueue.familyIndex = index;
            selectedQueue.queueCount = family.queueCount;
            selectedQueue.flags = family.queueFlags;
            selectedQueue.timestampValidBits = family.timestampValidBits;
        }
    }

    return bestScore >= 0;
}

struct Candidate {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    ComputeQueueInfo computeQueue{};
    int score = -1;
};

int deviceScore(
    const VkPhysicalDeviceProperties& properties,
    const ComputeQueueInfo& queue
) {
    int score = 0;

    switch (properties.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            score = 300;
            break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            score = 200;
            break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            score = 100;
            break;
        default:
            return -1;
    }

    // Keep device selection vendor/model agnostic. Adreno is a small
    // tie-breaker within the same device class, never above a discrete GPU.
    const auto name = lowercase(properties.deviceName);
    if (name.find("adreno") != std::string::npos) {
        score += 10;
    }

    if ((queue.flags & VK_QUEUE_GRAPHICS_BIT) == 0U) {
        score += 20;
    }
    return score;
}

Candidate selectPhysicalDevice(const VkInstance instance) {
    std::uint32_t count = 0;
    checkVk(
        vkEnumeratePhysicalDevices(instance, &count, nullptr),
        "vkEnumeratePhysicalDevices(count)"
    );

    if (count == 0U) {
        throw std::runtime_error(
            "No Vulkan physical devices were found by the loader."
        );
    }

    std::vector<VkPhysicalDevice> devices(count);
    checkVk(
        vkEnumeratePhysicalDevices(instance, &count, devices.data()),
        "vkEnumeratePhysicalDevices(list)"
    );

    Candidate selected;
    for (const auto physicalDevice : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);

        // ACE v0.1 does not silently select CPU/software Vulkan devices.
        if (!isHardwareGpuType(properties.deviceType) ||
            isKnownSoftwareDeviceName(properties.deviceName) ||
            !isAtLeastVulkan11(properties.apiVersion)) {
            continue;
        }

        ComputeQueueInfo queue{};
        if (!findComputeQueue(physicalDevice, queue)) {
            continue;
        }

        const int score = deviceScore(properties, queue);
        if (score > selected.score) {
            selected.handle = physicalDevice;
            selected.properties = properties;
            selected.computeQueue = queue;
            selected.score = score;
        }
    }

    if (selected.handle == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "No supported hardware Vulkan GPU with a compute queue was found. "
            "CPU/software Vulkan devices are intentionally excluded."
        );
    }

    return selected;
}

std::string queueFlagsString(const VkQueueFlags flags) {
    std::string result;
    const auto add = [&result](const char* name) {
        if (!result.empty()) {
            result += " | ";
        }
        result += name;
    };

    if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0U) add("GRAPHICS");
    if ((flags & VK_QUEUE_COMPUTE_BIT) != 0U) add("COMPUTE");
    if ((flags & VK_QUEUE_TRANSFER_BIT) != 0U) add("TRANSFER");
    if ((flags & VK_QUEUE_SPARSE_BINDING_BIT) != 0U) add("SPARSE_BINDING");
    if (result.empty()) result = "NONE";
    return result;
}

std::string memoryPropertyFlagsString(const VkMemoryPropertyFlags flags) {
    std::string result;
    const auto add = [&result](const char* name) {
        if (!result.empty()) {
            result += " | ";
        }
        result += name;
    };

    if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U) add("DEVICE_LOCAL");
    if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) add("HOST_VISIBLE");
    if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U) add("HOST_COHERENT");
    if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U) add("HOST_CACHED");
    if ((flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0U) add("LAZILY_ALLOCATED");
    if ((flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0U) add("PROTECTED");
    if (result.empty()) result = "NONE";
    return result;
}

std::string memoryHeapFlagsString(const VkMemoryHeapFlags flags) {
    std::string result;
    if ((flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U) {
        result = "DEVICE_LOCAL";
    }
#ifdef VK_MEMORY_HEAP_MULTI_INSTANCE_BIT
    if ((flags & VK_MEMORY_HEAP_MULTI_INSTANCE_BIT) != 0U) {
        if (!result.empty()) result += " | ";
        result += "MULTI_INSTANCE";
    }
#endif
    if (result.empty()) result = "NONE";
    return result;
}

const char* deviceTypeString(const VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "Other";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
        default: return "Unknown";
    }
}

} // namespace

VulkanContext::VulkanContext(const VulkanContextOptions& options)
    : options_(options) {
    try {
        initialize();
    } catch (...) {
        shutdown();
        throw;
    }
}

VulkanContext::~VulkanContext() {
    shutdown();
}

void VulkanContext::initialize() {
    const VkResult loaderResult = vkEnumerateInstanceVersion(&loaderVersion_);
    if (loaderResult == VK_ERROR_INCOMPATIBLE_DRIVER) {
        loaderVersion_ = VK_API_VERSION_1_0;
    } else {
        checkVk(loaderResult, "vkEnumerateInstanceVersion");
    }

    if (!isAtLeastVulkan11(loaderVersion_)) {
        throw std::runtime_error(
            "ACE requires a Vulkan 1.1-capable loader."
        );
    }

    const auto availableLayers = instanceLayers();
    const auto availableExtensions = instanceExtensions();

    diagnostics_.validationLayerAvailable = hasLayer(
        availableLayers, "VK_LAYER_KHRONOS_validation"
    );
    diagnostics_.debugUtilsAvailable = hasExtension(
        availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME
    );

    const bool validationRequested =
        options_.enableValidation || options_.requireValidation;
    if (options_.requireValidation &&
        !diagnostics_.validationLayerAvailable) {
        throw std::runtime_error(
            "Validation was required, but VK_LAYER_KHRONOS_validation "
            "is not installed or discoverable by the Vulkan loader."
        );
    }

    diagnostics_.validationEnabled =
        validationRequested && diagnostics_.validationLayerAvailable;
    diagnostics_.debugUtilsEnabled =
        options_.enableDebugUtils && diagnostics_.debugUtilsAvailable;

    const char* validationLayerName = "VK_LAYER_KHRONOS_validation";
    const char* debugExtensionName = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;

    VkDebugUtilsMessengerCreateInfoEXT debugInfo{};
    if (diagnostics_.debugUtilsEnabled) {
        debugInfo.sType =
            VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugInfo.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugInfo.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugInfo.pfnUserCallback = debugMessageCallback;
    }

    VkApplicationInfo applicationInfo{};
    applicationInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    applicationInfo.pApplicationName = "ACE Device Info";
    applicationInfo.applicationVersion = VK_MAKE_VERSION(
        ACE_VERSION_MAJOR, ACE_VERSION_MINOR, ACE_VERSION_PATCH
    );
    applicationInfo.pEngineName = "Adreno Compute Engine";
    applicationInfo.engineVersion = VK_MAKE_VERSION(
        ACE_VERSION_MAJOR, ACE_VERSION_MINOR, ACE_VERSION_PATCH
    );
    applicationInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pNext =
        diagnostics_.debugUtilsEnabled ? &debugInfo : nullptr;
    instanceInfo.pApplicationInfo = &applicationInfo;
    instanceInfo.enabledLayerCount =
        diagnostics_.validationEnabled ? 1U : 0U;
    instanceInfo.ppEnabledLayerNames =
        diagnostics_.validationEnabled ? &validationLayerName : nullptr;
    instanceInfo.enabledExtensionCount =
        diagnostics_.debugUtilsEnabled ? 1U : 0U;
    instanceInfo.ppEnabledExtensionNames =
        diagnostics_.debugUtilsEnabled ? &debugExtensionName : nullptr;

    checkVk(
        vkCreateInstance(&instanceInfo, nullptr, &instance_),
        "vkCreateInstance"
    );

    instanceApiVersion_ = VK_API_VERSION_1_1;

    if (diagnostics_.debugUtilsEnabled) {
        const auto createDebugMessenger =
            reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(
                    instance_, "vkCreateDebugUtilsMessengerEXT"
                )
            );
        if (createDebugMessenger == nullptr) {
            throw std::runtime_error(
                "VK_EXT_debug_utils was enabled, but "
                "vkCreateDebugUtilsMessengerEXT could not be loaded."
            );
        }

        checkVk(
            createDebugMessenger(
                instance_, &debugInfo, nullptr, &debugMessenger_
            ),
            "vkCreateDebugUtilsMessengerEXT"
        );
    }

    const Candidate candidate = selectPhysicalDevice(instance_);
    physicalDevice_ = candidate.handle;
    info_.properties = candidate.properties;
    info_.computeQueue = candidate.computeQueue;

    vkGetPhysicalDeviceFeatures(physicalDevice_, &info_.features);
    vkGetPhysicalDeviceMemoryProperties(
        physicalDevice_, &info_.memoryProperties
    );

    info_.hasDriverProperties = supportsDriverProperties(
        physicalDevice_, info_.properties.apiVersion
    );

#if defined(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)
    if (info_.hasDriverProperties) {
        VkPhysicalDeviceDriverProperties driverProperties{};
        driverProperties.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;

        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &driverProperties;

        vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
        info_.driverName = driverProperties.driverName;
        info_.driverInfo = driverProperties.driverInfo;
    }
#endif

    const float queuePriority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = info_.computeQueue.familyIndex;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    // P1 deliberately enables no optional device features or extensions.
    VkPhysicalDeviceFeatures enabledFeatures{};

    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.pEnabledFeatures = &enabledFeatures;

    checkVk(
        vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_),
        "vkCreateDevice"
    );

    vkGetDeviceQueue(
        device_,
        info_.computeQueue.familyIndex,
        0,
        &computeQueue_
    );

    if (computeQueue_ == VK_NULL_HANDLE) {
        throw std::runtime_error(
            "vkGetDeviceQueue returned a null compute queue."
        );
    }

    VkCommandPoolCreateInfo commandPoolInfo{};
    commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandPoolInfo.flags =
        VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    commandPoolInfo.queueFamilyIndex = info_.computeQueue.familyIndex;

    checkVk(
        vkCreateCommandPool(
            device_, &commandPoolInfo, nullptr, &commandPool_
        ),
        "vkCreateCommandPool"
    );
}

void VulkanContext::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        // Prevent queue submission or command-pool mutation during teardown.
        std::lock_guard<std::mutex> lock(queueMutex_);
        const VkResult idleResult = vkDeviceWaitIdle(device_);
        if (idleResult != VK_SUCCESS) {
            std::cerr << "[ACE] vkDeviceWaitIdle during shutdown failed: "
                      << vkResultName(idleResult) << " ("
                      << static_cast<int>(idleResult) << ")\n";
        }
        if (commandPool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            commandPool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        computeQueue_ = VK_NULL_HANDLE;
    }

    if (debugMessenger_ != VK_NULL_HANDLE &&
        instance_ != VK_NULL_HANDLE) {
        const auto destroyDebugMessenger =
            reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(
                    instance_, "vkDestroyDebugUtilsMessengerEXT"
                )
            );
        if (destroyDebugMessenger != nullptr) {
            destroyDebugMessenger(instance_, debugMessenger_, nullptr);
        }
        debugMessenger_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }

    physicalDevice_ = VK_NULL_HANDLE;
}

const DeviceInfo& VulkanContext::deviceInfo() const noexcept {
    return info_;
}

const RuntimeDiagnostics& VulkanContext::diagnostics() const noexcept {
    return diagnostics_;
}

std::uint32_t VulkanContext::loaderVersion() const noexcept {
    return loaderVersion_;
}

std::uint32_t VulkanContext::instanceApiVersion() const noexcept {
    return instanceApiVersion_;
}

VkDevice VulkanContext::device() const noexcept {
    return device_;
}

VkPhysicalDevice VulkanContext::physicalDevice() const noexcept {
    return physicalDevice_;
}

VulkanSubmission::VulkanSubmission(
    VulkanContext* context,
    const VkCommandBuffer commandBuffer,
    const VkFence fence
) noexcept
    : context_(context), commandBuffer_(commandBuffer), fence_(fence) {}

VulkanSubmission::~VulkanSubmission() noexcept {
    resetNoThrow();
}

VulkanSubmission::VulkanSubmission(VulkanSubmission&& other) noexcept
    : context_(other.context_),
      commandBuffer_(other.commandBuffer_),
      fence_(other.fence_) {
    other.context_ = nullptr;
    other.commandBuffer_ = VK_NULL_HANDLE;
    other.fence_ = VK_NULL_HANDLE;
}

VulkanSubmission& VulkanSubmission::operator=(VulkanSubmission&& other) noexcept {
    if (this != &other) {
        resetNoThrow();
        context_ = other.context_;
        commandBuffer_ = other.commandBuffer_;
        fence_ = other.fence_;
        other.context_ = nullptr;
        other.commandBuffer_ = VK_NULL_HANDLE;
        other.fence_ = VK_NULL_HANDLE;
    }
    return *this;
}

bool VulkanSubmission::valid() const noexcept {
    return context_ != nullptr && commandBuffer_ != VK_NULL_HANDLE &&
           fence_ != VK_NULL_HANDLE;
}

void VulkanSubmission::wait() {
    if (!valid()) return;
    context_->waitSubmission(fence_);
    context_->releaseSubmission(commandBuffer_, fence_);
    context_ = nullptr;
    commandBuffer_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE;
}

bool VulkanSubmission::isComplete() {
    if (!valid()) return true;
    if (!context_->querySubmission(fence_)) return false;
    context_->releaseSubmission(commandBuffer_, fence_);
    context_ = nullptr;
    commandBuffer_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE;
    return true;
}

void VulkanSubmission::resetNoThrow() noexcept {
    if (!valid()) return;
    try {
        wait();
    } catch (const std::exception& error) {
        std::cerr << "[ACE] Waiting for Vulkan submission during destruction failed: "
                  << error.what() << '\n';
        if (context_ != nullptr) {
            context_->releaseSubmission(commandBuffer_, fence_);
        }
        context_ = nullptr;
        commandBuffer_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
    } catch (...) {
        if (context_ != nullptr) {
            context_->releaseSubmission(commandBuffer_, fence_);
        }
        context_ = nullptr;
        commandBuffer_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
    }
}

VulkanSubmission VulkanContext::submitCommandsAsync(
    const std::function<void(VkCommandBuffer)>& record
) {
    if (device_ == VK_NULL_HANDLE || commandPool_ == VK_NULL_HANDLE ||
        computeQueue_ == VK_NULL_HANDLE) {
        throw std::logic_error("VulkanContext is not ready for command submission.");
    }
    if (!record) {
        throw std::invalid_argument("Command recording callback must not be empty.");
    }

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    try {
        VkCommandBufferAllocateInfo allocateInfo{};
        allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocateInfo.commandPool = commandPool_;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;

        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            checkVk(
                vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer),
                "vkAllocateCommandBuffers"
            );
        }

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        checkVk(vkBeginCommandBuffer(commandBuffer, &beginInfo),
                "vkBeginCommandBuffer");

        record(commandBuffer);

        checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        checkVk(vkCreateFence(device_, &fenceInfo, nullptr, &fence),
                "vkCreateFence");

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        {
            // VkQueue is externally synchronized, but the GPU is not waited here.
            std::lock_guard<std::mutex> lock(queueMutex_);
            checkVk(vkQueueSubmit(computeQueue_, 1, &submitInfo, fence),
                    "vkQueueSubmit");
        }

        return VulkanSubmission(this, commandBuffer, fence);
    } catch (...) {
        if (fence != VK_NULL_HANDLE) {
            vkDestroyFence(device_, fence, nullptr);
        }
        if (commandBuffer != VK_NULL_HANDLE) {
            std::lock_guard<std::mutex> lock(queueMutex_);
            vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
        }
        throw;
    }
}

void VulkanContext::submitCommands(
    const std::function<void(VkCommandBuffer)>& record
) {
    auto submission = submitCommandsAsync(record);
    submission.wait();
}

void VulkanContext::waitSubmission(const VkFence fence) {
    if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        throw std::logic_error("Cannot wait on an invalid Vulkan submission.");
    }
    checkVk(
        vkWaitForFences(
            device_, 1, &fence, VK_TRUE,
            std::numeric_limits<std::uint64_t>::max()
        ),
        "vkWaitForFences"
    );
}

bool VulkanContext::querySubmission(const VkFence fence) {
    if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        throw std::logic_error("Cannot query an invalid Vulkan submission.");
    }
    const VkResult status = vkGetFenceStatus(device_, fence);
    if (status == VK_NOT_READY) return false;
    checkVk(status, "vkGetFenceStatus");
    return true;
}

void VulkanContext::releaseSubmission(
    const VkCommandBuffer commandBuffer,
    const VkFence fence
) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lock(queueMutex_);
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence, nullptr);
    }
    if (commandBuffer != VK_NULL_HANDLE && commandPool_ != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }
}

void VulkanContext::copyBuffer(
    const VkBuffer source,
    const VkBuffer destination,
    const VkBufferCopy& region,
    const VkPipelineStageFlags sourceStage,
    const VkAccessFlags sourceAccess,
    const VkPipelineStageFlags destinationStage,
    const VkAccessFlags destinationAccess
) {
    if (source == VK_NULL_HANDLE || destination == VK_NULL_HANDLE) {
        throw std::invalid_argument("Buffer copy handles must not be null.");
    }
    if (source == destination) {
        throw std::invalid_argument("Buffer copy source and destination must differ.");
    }
    if (region.size == 0U) {
        return;
    }
    if (sourceStage == 0U || destinationStage == 0U) {
        throw std::invalid_argument("Buffer copy pipeline stages must not be zero.");
    }

    submitCommands([=](const VkCommandBuffer commandBuffer) {
        VkBufferMemoryBarrier sourceBarrier{};
        sourceBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        sourceBarrier.srcAccessMask = sourceAccess;
        sourceBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        sourceBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sourceBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sourceBarrier.buffer = source;
        sourceBarrier.offset = region.srcOffset;
        sourceBarrier.size = region.size;

        vkCmdPipelineBarrier(
            commandBuffer,
            sourceStage,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0, nullptr,
            1, &sourceBarrier,
            0, nullptr
        );

        vkCmdCopyBuffer(commandBuffer, source, destination, 1, &region);

        VkBufferMemoryBarrier destinationBarrier{};
        destinationBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        destinationBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        destinationBarrier.dstAccessMask = destinationAccess;
        destinationBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        destinationBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        destinationBarrier.buffer = destination;
        destinationBarrier.offset = region.dstOffset;
        destinationBarrier.size = region.size;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            destinationStage,
            0,
            0, nullptr,
            1, &destinationBarrier,
            0, nullptr
        );
    });
}

std::string vulkanVersionString(const std::uint32_t version) {
    std::ostringstream output;
    output << VK_VERSION_MAJOR(version) << '.'
           << VK_VERSION_MINOR(version) << '.'
           << VK_VERSION_PATCH(version);
    return output.str();
}

void printDeviceReport(
    std::ostream& output,
    const VulkanContext& context
) {
    const auto& info = context.deviceInfo();
    const auto& properties = info.properties;
    const auto& limits = properties.limits;
    const auto& memory = info.memoryProperties;

    output << "============================================\n"
           << " Adreno Compute Engine - Device Information\n"
           << "============================================\n";
    output << "ACE version             : "
           << ACE_VERSION_STRING << '\n'
           << "Build mode              : "
           << buildModeName() << '\n';
    output << "Vulkan loader version   : "
           << vulkanVersionString(context.loaderVersion()) << '\n';
    output << "Instance API version    : "
           << vulkanVersionString(context.instanceApiVersion()) << '\n';
    output << "Physical device         : " << properties.deviceName << '\n';
    output << "Device type             : "
           << deviceTypeString(properties.deviceType) << '\n';
    output << "Vendor ID               : 0x"
           << std::hex << properties.vendorID << '\n';
    output << "Device ID               : 0x"
           << properties.deviceID << std::dec << '\n';
    output << "Device API version      : "
           << vulkanVersionString(properties.apiVersion) << '\n';
    output << "Driver version (raw)    : "
           << properties.driverVersion << '\n';

    if (info.hasDriverProperties) {
        output << "Driver name             : "
               << (info.driverName.empty() ? "(not reported)" : info.driverName)
               << '\n';
        output << "Driver info             : "
               << (info.driverInfo.empty() ? "(not reported)" : info.driverInfo)
               << '\n';
    } else {
        output << "Driver properties      : unavailable (extension/core version unsupported)\n";
    }

    const auto& diagnostics = context.diagnostics();
    output << "\n[Runtime diagnostics]\n"
           << "Validation layer available: "
           << (diagnostics.validationLayerAvailable ? "yes" : "no") << '\n'
           << "Validation layer enabled  : "
           << (diagnostics.validationEnabled ? "yes" : "no") << '\n'
           << "Debug utils available     : "
           << (diagnostics.debugUtilsAvailable ? "yes" : "no") << '\n'
           << "Debug messenger enabled  : "
           << (diagnostics.debugUtilsEnabled ? "yes" : "no") << '\n';

    output << "\n[Compute queue]\n"
           << "Family index            : " << info.computeQueue.familyIndex << '\n'
           << "Queue family count     : " << info.computeQueue.queueCount << '\n'
           << "Queue flags             : "
           << queueFlagsString(info.computeQueue.flags) << '\n'
           << "Timestamp valid bits    : "
           << info.computeQueue.timestampValidBits << '\n'
           << "GPU timestamps          : "
           << (info.computeQueue.timestampValidBits > 0U ? "supported" : "unavailable")
           << '\n';

    output << "\n[Compute limits]\n"
           << "Max workgroup count     : "
           << limits.maxComputeWorkGroupCount[0] << " x "
           << limits.maxComputeWorkGroupCount[1] << " x "
           << limits.maxComputeWorkGroupCount[2] << '\n'
           << "Max workgroup size      : "
           << limits.maxComputeWorkGroupSize[0] << " x "
           << limits.maxComputeWorkGroupSize[1] << " x "
           << limits.maxComputeWorkGroupSize[2] << '\n'
           << "Max invocations         : "
           << limits.maxComputeWorkGroupInvocations << '\n'
           << "Shared memory/workgroup: "
           << limits.maxComputeSharedMemorySize << " bytes\n"
           << "Max storage buffer      : "
           << limits.maxStorageBufferRange << " bytes\n"
           << "Max push constants      : "
           << limits.maxPushConstantsSize << " bytes\n"
           << "Storage offset alignment: "
           << limits.minStorageBufferOffsetAlignment << " bytes\n"
           << "Non-coherent atom size  : "
           << limits.nonCoherentAtomSize << " bytes\n"
           << "Timestamp period        : "
           << std::fixed << std::setprecision(4)
           << limits.timestampPeriod << " ns\n";

    output << "\n[Queried device features (not enabled by ACE v0.1)]\n"
           << "shaderInt16             : "
           << (info.features.shaderInt16 == VK_TRUE ? "yes" : "no") << '\n'
           << "shaderInt64             : "
           << (info.features.shaderInt64 == VK_TRUE ? "yes" : "no") << '\n'
           << "shaderFloat64           : "
           << (info.features.shaderFloat64 == VK_TRUE ? "yes" : "no") << '\n';

    output << "\n[Memory heaps]\n";
    for (std::uint32_t index = 0; index < memory.memoryHeapCount; ++index) {
        const auto& heap = memory.memoryHeaps[index];
        const double sizeMiB =
            static_cast<double>(heap.size) / (1024.0 * 1024.0);
        output << "Heap " << index << "               : "
               << std::fixed << std::setprecision(2) << sizeMiB
               << " MiB, flags=" << memoryHeapFlagsString(heap.flags)
               << '\n';
    }

    output << "\n[Memory types]\n";
    for (std::uint32_t index = 0; index < memory.memoryTypeCount; ++index) {
        const auto& type = memory.memoryTypes[index];
        output << "Type " << index
               << " (heap " << type.heapIndex << ") : "
               << memoryPropertyFlagsString(type.propertyFlags)
               << '\n';
    }

    output << "\n[Selection policy]\n"
           << "CPU/software Vulkan devices are excluded. Adreno 618 is preferred; "
              "the selected hardware device is reported explicitly.\n"
           << "Logical device and one compute queue were created successfully.\n";
}

} // namespace ace
