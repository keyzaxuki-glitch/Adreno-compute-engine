#!/bin/sh
# Adreno Compute Engine: read-only environment diagnostic for postmarketOS/Alpine.
# No packages are installed, no settings are changed, and no network requests are made.

set -u
umask 077

STAMP=$(date '+%Y%m%d-%H%M%S' 2>/dev/null || printf 'unknown-time')
OUT=${1:-"ace-env-report-${STAMP}.txt"}
TMP=${TMPDIR:-/tmp}/ace-vulkan-info-$$.txt

if ! : > "$OUT" 2>/dev/null; then
    printf 'ERROR: cannot write report: %s\n' "$OUT" >&2
    exit 1
fi

exec 3>&1
exec >"$OUT" 2>&1

cleanup() {
    rm -f "$TMP"
}
trap cleanup EXIT HUP INT TERM

section() {
    printf '\n\n============================================================\n'
    printf '%s\n' "$1"
    printf '============================================================\n'
}

run_version() {
    label=$1
    shift
    printf '\n--- %s ---\n' "$label"
    if command -v "$1" >/dev/null 2>&1; then
        "$@" 2>&1
        rc=$?
        printf '[exit status: %s]\n' "$rc"
    else
        printf 'NOT FOUND\n'
    fi
}

section 'Adreno Compute Engine (ACE) - Environment Report'
printf 'Generated: %s\n' "$(date 2>/dev/null || printf 'unknown')"
printf 'Report path: %s\n' "$OUT"
printf 'Collection mode: read-only; no package installation or configuration changes.\n'
printf 'Privacy: user name, hostname, IP addresses, Wi-Fi credentials and kernel command line are not collected.\n'

section '1. Operating system and architecture'
if [ -r /etc/os-release ]; then
    cat /etc/os-release
else
    printf '/etc/os-release unavailable\n'
fi
run_version 'Kernel' uname -srmo
run_version 'Machine architecture' uname -m
run_version 'Word size' getconf LONG_BIT

section '2. CPU and memory'
if [ -r /proc/cpuinfo ]; then
    grep -Ei '^(processor|model name|hardware|model|cpu implementer|cpu part|architecture|features)[[:space:]]*:' /proc/cpuinfo | head -n 100 || true
else
    printf '/proc/cpuinfo unavailable\n'
fi
if [ -r /proc/meminfo ]; then
    grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree|CmaTotal|CmaFree):' /proc/meminfo || true
fi
run_version 'free -h (if available)' free -h

section '3. Compiler and build tools'
run_version 'GCC' gcc --version
run_version 'G++' g++ --version
run_version 'Clang' clang --version
run_version 'Clang++' clang++ --version
run_version 'CMake' cmake --version
run_version 'Ninja' ninja --version
run_version 'Make' make --version
run_version 'Git' git --version
run_version 'pkg-config' pkg-config --version

section '4. Shader and Vulkan command-line tools'
run_version 'glslangValidator' glslangValidator --version
run_version 'glslc' glslc --version
run_version 'SPIR-V validator' spirv-val --version
run_version 'SPIR-V disassembler' spirv-dis --version
run_version 'SPIR-V optimizer' spirv-opt --version

section '5. Vulkan development headers and pkg-config metadata'
for header in \
    /usr/include/vulkan/vulkan.h \
    /usr/local/include/vulkan/vulkan.h \
    /usr/include/vulkan/vulkan_core.h; do
    if [ -f "$header" ]; then
        printf 'FOUND: %s\n' "$header"
    else
        printf 'MISSING: %s\n' "$header"
    fi
done
run_version 'Vulkan pkg-config version' pkg-config --modversion vulkan
run_version 'Vulkan pkg-config compiler/linker flags' pkg-config --cflags --libs vulkan

section '6. Relevant installed Alpine packages'
if command -v apk >/dev/null 2>&1; then
    apk info -v 2>&1 | grep -Ei 'vulkan|mesa|turnip|freedreno|spirv|glslang|shaderc|cmake|ninja|make|gcc|g\+\+|clang|llvm|git|pkgconf|pkg-config|libstdc\+\+|build-base' | sort || true
    printf '\n--- Package database query for likely ACE dependencies ---\n'
    for package in \
        vulkan-loader vulkan-loader-dev vulkan-headers vulkan-tools \
        mesa mesa-dri-gallium mesa-gallium mesa-vulkan-freedreno \
        glslang glslang-dev glslang-tools spirv-tools spirv-tools-dev \
        cmake ninja build-base gcc g++ clang llvm pkgconf; do
        if apk info -e "$package" >/dev/null 2>&1; then
            printf 'INSTALLED: %s\n' "$package"
        else
            printf 'not installed: %s\n' "$package"
        fi
    done
else
    printf 'apk command not found\n'
fi

section '7. Vulkan device summary'
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>&1
    printf '\n[summary command exit status: %s]\n' "$?"
else
    printf 'vulkaninfo not found; Vulkan runtime details cannot be queried.\n'
fi

section '8. Vulkan device, compute limits, queues, memory and extensions'
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo >"$TMP" 2>&1
    vk_rc=$?
    printf 'vulkaninfo full-query exit status: %s\n' "$vk_rc"
    if [ -s "$TMP" ]; then
        grep -Ei \
            '(^GPU[0-9]+:|deviceName|deviceType|deviceID|vendorID|apiVersion|driverVersion|driverName|driverInfo|pipelineCacheUUID|timestampPeriod|timestampComputeAndGraphics|maxComputeWorkGroupCount|maxComputeWorkGroupInvocations|maxComputeWorkGroupSize|maxComputeSharedMemorySize|maxComputeWorkgroupSubgroups|subgroupSize|supportedStages|supportedOperations|shaderInt16|shaderInt64|shaderFloat64|shaderFloat16|maxMemoryAllocationCount|maxStorageBufferRange|maxPushConstantsSize|minStorageBufferOffsetAlignment|nonCoherentAtomSize|bufferImageGranularity|queueFamilyProperties|queueFamilies|queueFlags|queueCount|timestampValidBits|minImageTransferGranularity|memoryHeaps|memoryTypes|heapSize|heapFlags|propertyFlags|memoryTypeBits|VK_KHR_|VK_EXT_)' \
            "$TMP" | head -n 260 || true
        printf '\n--- Vulkan diagnostic messages (if any) ---\n'
        grep -Ei '(error|warning|failed|cannot|could not|not found)' "$TMP" | head -n 80 || true
    else
        printf 'vulkaninfo produced no output.\n'
    fi
else
    printf 'vulkaninfo not found.\n'
fi

section '9. Vulkan ICD and explicit layer manifests'
for dir in /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/local/share/vulkan/icd.d; do
    if [ -d "$dir" ]; then
        printf '\nDirectory: %s\n' "$dir"
        find "$dir" -maxdepth 1 -type f -print 2>/dev/null
        find "$dir" -maxdepth 1 -type f -name '*.json' -exec grep -H -E '"(name|library_path|api_version)"' {} \; 2>/dev/null || true
    fi
done
for dir in /usr/share/vulkan/explicit_layer.d /etc/vulkan/explicit_layer.d /usr/local/share/vulkan/explicit_layer.d; do
    if [ -d "$dir" ]; then
        printf '\nDirectory: %s\n' "$dir"
        find "$dir" -maxdepth 1 -type f -print 2>/dev/null
        find "$dir" -maxdepth 1 -type f -name '*.json' -exec grep -H -E '"(name|library_path|api_version)"' {} \; 2>/dev/null || true
    fi
done

section '10. GPU device nodes and DRM driver'
if [ -d /dev/dri ]; then
    ls -la /dev/dri 2>&1
else
    printf '/dev/dri does not exist\n'
fi
for node in /sys/class/drm/renderD128/device/uevent /sys/class/drm/card0/device/uevent; do
    if [ -r "$node" ]; then
        printf '\n--- %s ---\n' "$node"
        grep -E '^(DRIVER|PCI_ID|PCI_SLOT_NAME|MODALIAS|OF_COMPATIBLE_)[^=]*=' "$node" || true
    fi
done
for link in /sys/class/drm/renderD128/device/driver /sys/class/drm/card0/device/driver; do
    if [ -L "$link" ]; then
        printf '%s -> %s\n' "$link" "$(readlink "$link" 2>/dev/null || true)"
    fi
done

section '11. Relevant runtime environment variables'
for var in VK_ICD_FILENAMES VK_DRIVER_FILES VK_LAYER_PATH VK_INSTANCE_LAYERS VK_LOADER_DEBUG MESA_VK_DEVICE_SELECT LD_LIBRARY_PATH; do
    eval 'value=${'"$var"'-}'
    if [ -n "$value" ]; then
        printf '%s=%s\n' "$var" "$value"
    else
        printf '%s=(unset)\n' "$var"
    fi
done

section '12. Shared Vulkan libraries'
for dir in /usr/lib /lib /usr/local/lib; do
    if [ -d "$dir" ]; then
        find "$dir" -maxdepth 3 -type f \( -name 'libvulkan*.so*' -o -name '*vulkan*freedreno*.so*' \) -print 2>/dev/null
    fi
done

section '13. End of report'
printf 'Collection completed: %s\n' "$(date 2>/dev/null || printf 'unknown')"
printf 'No packages were installed and no system settings were modified.\n'

exec 1>&3 2>&3
printf 'ACE environment report created: %s\n' "$OUT"
printf 'Report size: '
wc -c < "$OUT" | tr -d ' '
printf ' bytes\n'
printf 'Review before sharing; the report intentionally excludes usernames, hostnames, IP addresses and secrets.\n'
printf 'To display it: cat "%s"\n' "$OUT"
