cmake_minimum_required(VERSION 3.20)

project(AdrenoComputeEngine
    VERSION 0.1.0
    DESCRIPTION "Portable Vulkan compute foundation for Qualcomm Adreno GPUs"
    LANGUAGES CXX
)

option(ACE_BUILD_DEVICE_INFO "Build the Vulkan device information utility" ON)
option(ACE_BUILD_BUFFER_TEST "Build the staged GPU buffer-copy test" ON)
option(ACE_BUILD_COMPUTE_TEST "Build compute tests and benchmarks" ON)
option(ACE_BUILD_EXAMPLES "Build the public API example" ON)
option(ACE_DEVELOPMENT_MODE "Enable Development-mode diagnostics and assertions" OFF)
option(ACE_VALIDATE_SPIRV "Validate generated SPIR-V with spirv-val" ${ACE_DEVELOPMENT_MODE})
option(ACE_ENABLE_GPU_TESTS "Register tests that require a physical Vulkan compute device" OFF)
option(ACE_BUILD_OPT_EXPERIMENTS "Build isolated experimental matmul shader variants" OFF)
option(ACE_REQUIRE_CANDIDATE_COVERAGE "Require full register2x16 candidate test coverage" OFF)

if(ACE_DEVELOPMENT_MODE AND CMAKE_BUILD_TYPE AND
   NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(FATAL_ERROR
        "ACE_DEVELOPMENT_MODE requires CMAKE_BUILD_TYPE=Debug. "
        "Use the development CMake preset or choose Production mode."
    )
endif()

if(ACE_VALIDATE_SPIRV)
    find_program(SPIRV_VAL NAMES spirv-val REQUIRED)
endif()

# Benchmark provenance: carry the exact configured build type so a Debug build
# can never claim Release/Production.
set(ACE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
if(NOT ACE_BUILD_TYPE)
    set(ACE_BUILD_TYPE "unknown")
endif()

if(ACE_ENABLE_GPU_TESTS AND
   (NOT ACE_BUILD_DEVICE_INFO OR NOT ACE_BUILD_BUFFER_TEST OR
    NOT ACE_BUILD_COMPUTE_TEST OR NOT ACE_BUILD_EXAMPLES))
    message(FATAL_ERROR
        "ACE_ENABLE_GPU_TESTS requires device info, buffer tests, compute tests, and examples."
    )
endif()

find_package(Vulkan 1.1 REQUIRED)

function(ace_apply_build_settings target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    if(NOT "${target}" STREQUAL "ace_core")
        target_compile_definitions(${target} PRIVATE
            ACE_DEVELOPMENT_MODE=$<BOOL:${ACE_DEVELOPMENT_MODE}>
        )
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(ACE_DEVELOPMENT_MODE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_definitions(${target} PRIVATE _GLIBCXX_ASSERTIONS=1)
        target_compile_options(${target} PRIVATE -fno-omit-frame-pointer)
    endif()
endfunction()

add_library(ace_core
    src/error.cpp
    src/vulkan_context.cpp
    src/buffer.cpp
    src/compute_pipeline.cpp
    src/profiler.cpp
    src/engine.cpp
)
add_library(ACE::Core ALIAS ace_core)
set_target_properties(ace_core PROPERTIES EXPORT_NAME Core)
target_compile_features(ace_core PUBLIC cxx_std_17)
target_compile_definitions(ace_core PUBLIC
    ACE_DEVELOPMENT_MODE=$<BOOL:${ACE_DEVELOPMENT_MODE}>
)
target_compile_definitions(ace_core PRIVATE
    ACE_BUILD_TYPE="${ACE_BUILD_TYPE}"
)
ace_apply_build_settings(ace_core)

target_include_directories(ace_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(ace_core PUBLIC Vulkan::Vulkan)

if(ACE_BUILD_DEVICE_INFO)
    add_executable(ace-device-info src/main.cpp)
    target_link_libraries(ace-device-info PRIVATE ace_core)
    ace_apply_build_settings(ace-device-info)
endif()

if(ACE_BUILD_BUFFER_TEST)
    add_executable(ace-buffer-test tests/buffer_roundtrip.cpp)
    target_link_libraries(ace-buffer-test PRIVATE ace_core)
    ace_apply_build_settings(ace-buffer-test)
endif()

if(ACE_BUILD_COMPUTE_TEST)
    find_package(Git REQUIRED)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
        OUTPUT_VARIABLE ACE_BUILD_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE ACE_BUILD_COMMIT_RESULT
    )
    string(LENGTH "${ACE_BUILD_COMMIT}" ACE_BUILD_COMMIT_LENGTH)
    if(NOT ACE_BUILD_COMMIT_RESULT EQUAL 0 OR
       NOT ACE_BUILD_COMMIT MATCHES "^[0-9a-fA-F]+$" OR
       NOT ACE_BUILD_COMMIT_LENGTH EQUAL 40)
        message(FATAL_ERROR "Cannot capture a verifiable full Git HEAD for ACE build identity")
    endif()
    find_program(GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)
    set(ACE_SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    set(ACE_BUILD_IDENTITY_FILE "${CMAKE_CURRENT_BINARY_DIR}/ace-build-identity.json")
    set(ACE_IDENTITY_STATE_FILE "${CMAKE_CURRENT_BINARY_DIR}/ace-identity-inputs.txt")
    if(ACE_BUILD_OPT_EXPERIMENTS)
        set(ACE_IDENTITY_SHADER_NAMES vector_add copy reduction matmul_naive
            matmul_tiled_8 matmul_tiled matmul_tiled_32 matmul_register2x16
            matmul_unrolled_16)
    else()
        set(ACE_IDENTITY_SHADER_NAMES vector_add copy reduction matmul_naive
            matmul_tiled_8 matmul_tiled matmul_tiled_32 matmul_register2x16)
    endif()
    set(ACE_IDENTITY_COMMON
        -DACE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        -DACE_EXPECTED_REVISION=${ACE_BUILD_COMMIT}
        -DACE_STATE_FILE=${ACE_IDENTITY_STATE_FILE}
        -DGIT_EXECUTABLE=${GIT_EXECUTABLE})
    # cmake parses -D options after -P as script arguments, so -P stays last.
    add_custom_target(ace-identity-preflight
        COMMAND ${CMAKE_COMMAND} -DACE_MODE=snapshot ${ACE_IDENTITY_COMMON}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ACEIdentity.cmake
        VERBATIM)
    function(ace_compile_shader shader_name)
        set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader_name}.comp")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/experiments/${shader_name}.comp")
            set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/experiments/${shader_name}.comp")
        endif()
        set(output "${ACE_SHADER_OUTPUT_DIR}/${shader_name}.spv")
        if(ACE_VALIDATE_SPIRV)
            add_custom_command(
                OUTPUT "${output}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${ACE_SHADER_OUTPUT_DIR}"
                COMMAND ${GLSLANG_VALIDATOR}
                        --target-env vulkan1.1
                        -V "${source}"
                        -o "${output}"
                COMMAND ${SPIRV_VAL} --target-env vulkan1.1 "${output}"
                DEPENDS "${source}"
                COMMENT "Compiling and validating ${shader_name}.comp"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT "${output}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${ACE_SHADER_OUTPUT_DIR}"
                COMMAND ${GLSLANG_VALIDATOR}
                        --target-env vulkan1.1
                        -V "${source}"
                        -o "${output}"
                DEPENDS "${source}"
                COMMENT "Compiling ${shader_name}.comp to Vulkan 1.1 SPIR-V"
                VERBATIM
            )
        endif()
        set(ACE_SHADER_OUTPUTS ${ACE_SHADER_OUTPUTS} "${output}" PARENT_SCOPE)
    endfunction()

    ace_compile_shader(vector_add)
    ace_compile_shader(copy)
    ace_compile_shader(reduction)
    ace_compile_shader(matmul_naive)
    ace_compile_shader(matmul_tiled_8)
    ace_compile_shader(matmul_tiled)
    ace_compile_shader(matmul_tiled_32)
    ace_compile_shader(matmul_register2x16)
    if(ACE_BUILD_OPT_EXPERIMENTS)
        ace_compile_shader(matmul_unrolled_16)
    endif()
    add_custom_target(ace-shaders DEPENDS ${ACE_SHADER_OUTPUTS})
    add_dependencies(ace-shaders ace-identity-preflight)

    add_executable(ace-vector-add-test tests/vector_add.cpp)
    add_dependencies(ace-vector-add-test ace-shaders)
    target_link_libraries(ace-vector-add-test PRIVATE ace_core)
    target_compile_definitions(ace-vector-add-test PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/vector_add.spv"
    )
    ace_apply_build_settings(ace-vector-add-test)

    add_executable(ace-vector-add-bench benchmarks/vector_add_bench.cpp)
    add_dependencies(ace-vector-add-bench ace-shaders)
    target_link_libraries(ace-vector-add-bench PRIVATE ace_core)
    target_include_directories(ace-vector-add-bench PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-vector-add-bench PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/vector_add.spv"
    )
    ace_apply_build_settings(ace-vector-add-bench)

    add_executable(ace-kernel-test tests/kernel_suite.cpp)
    add_dependencies(ace-kernel-test ace-shaders)
    target_link_libraries(ace-kernel-test PRIVATE ace_core)
    target_include_directories(ace-kernel-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-kernel-test PRIVATE
        ACE_COPY_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/copy.spv"
        ACE_REDUCTION_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/reduction.spv"
        ACE_MATMUL_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_naive.spv"
        ACE_MATMUL_TILED_8_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled_8.spv"
        ACE_MATMUL_TILED_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled.spv"
        ACE_MATMUL_TILED_32_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled_32.spv"
    )
    target_compile_definitions(ace-kernel-test PRIVATE
        ACE_HAS_MATMUL_REGISTER2X16=1
        ACE_MATMUL_REGISTER2X16_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_register2x16.spv"
    )
    ace_apply_build_settings(ace-kernel-test)

    find_package(Threads REQUIRED)

    add_executable(ace-parallel-for-rows-test tests/parallel_for_rows.cpp)
    target_include_directories(ace-parallel-for-rows-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks"
    )
    target_link_libraries(ace-parallel-for-rows-test PRIVATE Threads::Threads)
    ace_apply_build_settings(ace-parallel-for-rows-test)

    add_executable(ace-numerical-check-test tests/numerical_checks.cpp)
    target_include_directories(ace-numerical-check-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    ace_apply_build_settings(ace-numerical-check-test)

    add_executable(ace-benchmark-stats-test tests/benchmark_stats.cpp)
    target_include_directories(ace-benchmark-stats-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    ace_apply_build_settings(ace-benchmark-stats-test)

    add_executable(ace-benchmark-campaign-test tests/benchmark_campaign.cpp)
    target_include_directories(ace-benchmark-campaign-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-benchmark-campaign-test PRIVATE
        ACE_DEVELOPMENT_MODE=$<BOOL:${ACE_DEVELOPMENT_MODE}>
        ACE_BUILD_COMMIT="${ACE_BUILD_COMMIT}"
        ACE_BUILD_TYPE="${ACE_BUILD_TYPE}"
    )
    ace_apply_build_settings(ace-benchmark-campaign-test)

    add_executable(ace-benchmark-campaign benchmarks/benchmark_campaign.cpp)
    target_include_directories(ace-benchmark-campaign PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-benchmark-campaign PRIVATE
        ACE_DEVELOPMENT_MODE=$<BOOL:${ACE_DEVELOPMENT_MODE}>
        ACE_BUILD_COMMIT="${ACE_BUILD_COMMIT}"
        ACE_BUILD_TYPE="${ACE_BUILD_TYPE}"
        ACE_BUILD_IDENTITY_FILE="${ACE_BUILD_IDENTITY_FILE}"
        ACE_KERNEL_BENCH_EXECUTABLE="$<TARGET_FILE:ace-kernel-bench>"
        ACE_SHADER_DIR="${ACE_SHADER_OUTPUT_DIR}"
    )
    target_sources(ace-benchmark-campaign PRIVATE internal/ace/build_identity.cpp)
    target_link_libraries(ace-benchmark-campaign PRIVATE OpenSSL::Crypto)
    ace_apply_build_settings(ace-benchmark-campaign)

    # Test driver exercises campaign process/error paths with fake benchmarks;
    # identity enforcement itself is tested against the production binary.
    add_executable(ace-benchmark-campaign-test-driver benchmarks/benchmark_campaign.cpp)
    target_include_directories(ace-benchmark-campaign-test-driver PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-benchmark-campaign-test-driver PRIVATE
        ACE_TEST_IDENTITY_BYPASS=1
        ACE_DEVELOPMENT_MODE=$<BOOL:${ACE_DEVELOPMENT_MODE}>
        ACE_BUILD_COMMIT="${ACE_BUILD_COMMIT}"
        ACE_BUILD_TYPE="${ACE_BUILD_TYPE}"
    )
    ace_apply_build_settings(ace-benchmark-campaign-test-driver)

    enable_testing()
    add_test(
        NAME ace-parallel-for-rows
        COMMAND $<TARGET_FILE:ace-parallel-for-rows-test>
    )
    add_test(
        NAME ace-numerical-check
        COMMAND $<TARGET_FILE:ace-numerical-check-test>
    )
    add_test(
        NAME ace-benchmark-stats
        COMMAND $<TARGET_FILE:ace-benchmark-stats-test>
    )
    add_test(
        NAME ace-benchmark-campaign
        COMMAND $<TARGET_FILE:ace-benchmark-campaign-test>
                $<TARGET_FILE:ace-benchmark-campaign-test-driver>
                $<TARGET_FILE:ace-benchmark-campaign>
    )
    set_tests_properties(ace-benchmark-campaign PROPERTIES TIMEOUT 300)

    add_executable(ace-build-identity-test tests/build_identity.cpp
        internal/ace/build_identity.cpp)
    target_include_directories(ace-build-identity-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal")
    target_link_libraries(ace-build-identity-test PRIVATE OpenSSL::Crypto)
    ace_apply_build_settings(ace-build-identity-test)
    add_test(NAME ace-build-identity COMMAND $<TARGET_FILE:ace-build-identity-test>)
    add_test(NAME ace-build-identity-cmake
        COMMAND "${CMAKE_COMMAND}"
            -DACE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DACE_IDENTITY_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/cmake/ACEIdentity.cmake
            -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
            -DCMAKE_COMMAND=${CMAKE_COMMAND}
            -DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/identity-test
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_identity_cmake_test.cmake)

    add_executable(ace-kernel-bench benchmarks/kernel_bench.cpp)
    add_dependencies(ace-kernel-bench ace-shaders)
    target_link_libraries(ace-kernel-bench PRIVATE ace_core Threads::Threads OpenSSL::Crypto)
    target_include_directories(ace-kernel-bench PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/internal"
    )
    target_compile_definitions(ace-kernel-bench PRIVATE
        ACE_BUILD_COMMIT="${ACE_BUILD_COMMIT}"
        ACE_BUILD_TYPE="${ACE_BUILD_TYPE}"
        ACE_BUILD_IDENTITY_FILE="${ACE_BUILD_IDENTITY_FILE}"
        ACE_CAMPAIGN_EXECUTABLE="$<TARGET_FILE:ace-benchmark-campaign>"
        ACE_SHADER_DIR="${ACE_SHADER_OUTPUT_DIR}"
        ACE_COPY_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/copy.spv"
        ACE_REDUCTION_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/reduction.spv"
        ACE_MATMUL_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_naive.spv"
        ACE_MATMUL_TILED_8_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled_8.spv"
        ACE_MATMUL_TILED_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled.spv"
        ACE_MATMUL_TILED_32_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_tiled_32.spv"
    )
    target_sources(ace-kernel-bench PRIVATE internal/ace/build_identity.cpp)
    target_compile_definitions(ace-kernel-bench PRIVATE
        ACE_MATMUL_REGISTER2X16_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_register2x16.spv"
    )
    if(ACE_BUILD_OPT_EXPERIMENTS)
        target_compile_definitions(ace-kernel-bench PRIVATE
            ACE_MATMUL_UNROLLED_16_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/matmul_unrolled_16.spv"
        )
    endif()
    ace_apply_build_settings(ace-kernel-bench)

    add_executable(ace-public-api-test tests/public_api.cpp)
    add_dependencies(ace-public-api-test ace-shaders)
    target_link_libraries(ace-public-api-test PRIVATE ace_core)
    target_compile_definitions(ace-public-api-test PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/vector_add.spv"
    )
    ace_apply_build_settings(ace-public-api-test)

    add_executable(ace-async-dispatch-bench benchmarks/async_dispatch_bench.cpp)
    add_dependencies(ace-async-dispatch-bench ace-shaders)
    target_link_libraries(ace-async-dispatch-bench PRIVATE ACE::Core)
    target_compile_definitions(ace-async-dispatch-bench PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/vector_add.spv"
    )
    ace_apply_build_settings(ace-async-dispatch-bench)

    if(ACE_BUILD_EXAMPLES)
        add_executable(ace-vector-add-example examples/vector_add.cpp)
        add_dependencies(ace-vector-add-example ace-shaders)
        target_link_libraries(ace-vector-add-example PRIVATE ACE::Core)
        target_compile_definitions(ace-vector-add-example PRIVATE
            ACE_VECTOR_ADD_SPIRV_PATH="${ACE_SHADER_OUTPUT_DIR}/vector_add.spv"
        )
        ace_apply_build_settings(ace-vector-add-example)
    endif()
endif()

# The identity preflight is an always-run prerequisite, including up-to-date
# targets. Finalization rechecks source inputs and publishes artifact hashes.
if(ACE_BUILD_COMPUTE_TEST)
    add_dependencies(ace-benchmark-campaign ace-identity-preflight)
    add_dependencies(ace-benchmark-campaign-test-driver ace-identity-preflight)
    add_dependencies(ace-kernel-bench ace-identity-preflight)
    add_custom_target(ace-build-identity ALL
        COMMAND ${CMAKE_COMMAND} -DACE_MODE=manifest ${ACE_IDENTITY_COMMON}
            -DACE_MANIFEST=${ACE_BUILD_IDENTITY_FILE}
            -DACE_CAMPAIGN=$<TARGET_FILE:ace-benchmark-campaign>
            -DACE_KERNEL_BENCH=$<TARGET_FILE:ace-kernel-bench>
            -DACE_SHADER_DIR=${ACE_SHADER_OUTPUT_DIR}
            "-DACE_SHADER_NAMES=${ACE_IDENTITY_SHADER_NAMES}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ACEIdentity.cmake
        DEPENDS ace-benchmark-campaign ace-kernel-bench ace-shaders
        VERBATIM)
    # The generated sidecar must satisfy the same parser and digest rules the
    # benchmarks apply at run time.
    add_test(NAME ace-build-identity-manifest
        COMMAND $<TARGET_FILE:ace-build-identity-test>
                --manifest ${ACE_BUILD_IDENTITY_FILE}
                $<TARGET_FILE:ace-benchmark-campaign>
                $<TARGET_FILE:ace-kernel-bench>
                ${ACE_SHADER_OUTPUT_DIR})
endif()

if(ACE_ENABLE_GPU_TESTS)
    enable_testing()
    add_test(NAME ace-device-info COMMAND $<TARGET_FILE:ace-device-info>)
    add_test(NAME ace-buffer-roundtrip COMMAND $<TARGET_FILE:ace-buffer-test>)
    add_test(NAME ace-vector-add COMMAND $<TARGET_FILE:ace-vector-add-test>)
    if(ACE_REQUIRE_CANDIDATE_COVERAGE)
        set(ACE_KERNEL_SUITE_ARGS --require-candidate-coverage)
    else()
        set(ACE_KERNEL_SUITE_ARGS)
    endif()
    add_test(NAME ace-kernel-suite
             COMMAND $<TARGET_FILE:ace-kernel-test> ${ACE_KERNEL_SUITE_ARGS})
    add_test(NAME ace-public-api-example COMMAND $<TARGET_FILE:ace-vector-add-example>)
    add_test(NAME ace-public-api-contract COMMAND $<TARGET_FILE:ace-public-api-test>)
    set_tests_properties(
        ace-device-info ace-buffer-roundtrip ace-vector-add
        ace-kernel-suite ace-public-api-example ace-public-api-contract
        PROPERTIES LABELS "gpu" TIMEOUT 180
    )
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ace_core
    EXPORT ACETargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(ACE_BUILD_DEVICE_INFO)
    install(TARGETS ace-device-info RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(ACE_BUILD_BUFFER_TEST)
    install(TARGETS ace-buffer-test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(ACE_BUILD_COMPUTE_TEST)
    install(TARGETS ace-vector-add-test ace-vector-add-bench ace-kernel-test
                    ace-kernel-bench ace-public-api-test
                    ace-async-dispatch-bench
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(TARGETS ace-benchmark-campaign
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES ${ACE_SHADER_OUTPUTS}
            DESTINATION ${CMAKE_INSTALL_DATADIR}/ace/shaders)
    install(FILES "${ACE_BUILD_IDENTITY_FILE}"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/ace)
    if(ACE_BUILD_EXAMPLES)
        install(TARGETS ace-vector-add-example
                RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_package_config_file(
    cmake/ACEConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ACEConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ACE"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ACEConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(EXPORT ACETargets
    FILE ACETargets.cmake
    NAMESPACE ACE::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ACE"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/ACEConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ACEConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ACE"
)
